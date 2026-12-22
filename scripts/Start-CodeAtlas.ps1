param(
    [switch]$Stop,
    [switch]$NoBrowser
)

$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
$local = Join-Path $project '.codeatlas'
New-Item -ItemType Directory -Force -Path $local | Out-Null
$configPath = Join-Path $local 'local-launch.json'
$runtimePath = Join-Path $local 'local-runtime.json'

function Read-JsonFile($path) {
    if (Test-Path -LiteralPath $path) {
        Get-Content -LiteralPath $path -Raw -Encoding UTF8 | ConvertFrom-Json
    }
}

function Get-LocalJson($url) {
    try {
        Invoke-RestMethod -Uri $url -TimeoutSec 2 -UseBasicParsing -ErrorAction Stop
    } catch {
        $null
    }
}

function Get-OwnedProcess($record) {
    if ($null -eq $record) { return }
    $process = Get-Process -Id ([int]$record.id) -ErrorAction SilentlyContinue
    if ($process -and $process.StartTime.ToUniversalTime().Ticks.ToString() -eq $record.started) {
        $process
    }
}

function Get-ProcessRecord($process) {
    @{
        id = $process.Id
        started = $process.StartTime.ToUniversalTime().Ticks.ToString()
    }
}

function Stop-OwnedProcess($record) {
    $process = Get-OwnedProcess $record
    if ($process) {
        & taskkill.exe /PID $process.Id /T /F | Out-Null
        if ($LASTEXITCODE -ne 0 -and (Get-OwnedProcess $record)) {
            throw "Could not stop process $($process.Id)."
        }
    }
}

function Save-Run {
    $run | ConvertTo-Json | Set-Content -LiteralPath $runtimePath -Encoding UTF8
}

function Start-LocalProcess($executable, $arguments, $name) {
    $options = @{
        FilePath = $executable
        ArgumentList = $arguments
        WorkingDirectory = $project
        WindowStyle = 'Hidden'
        PassThru = $true
        RedirectStandardOutput = Join-Path $local "local-$name.log"
        RedirectStandardError = Join-Path $local "local-$name-error.log"
    }
    Start-Process @options
}

function Wait-LocalJson($url, $process, $name, $timeoutSeconds = 25) {
    $deadline = [DateTime]::UtcNow.AddSeconds($timeoutSeconds)
    while ([DateTime]::UtcNow -lt $deadline) {
        if ($process.HasExited) { break }
        $payload = Get-LocalJson $url
        if ($null -ne $payload) { return $payload }
        Start-Sleep -Milliseconds 350
    }
    throw "Service did not start at $url. See $(Join-Path $local "local-$name-error.log")."
}

function Resolve-ProjectPath($path) {
    if ([IO.Path]::IsPathRooted($path)) { return $path }
    Join-Path $project $path
}

$lockPath = Join-Path $local 'local-launch.lock'
$lock = [IO.File]::Open($lockPath, 'OpenOrCreate', 'ReadWrite', 'None')
try {
    $config = Read-JsonFile $configPath
    $previous = Read-JsonFile $runtimePath
    $run = @{ web = $previous.web; ollama = $previous.ollama; embedder = $previous.embedder }

    if ($Stop) {
        Stop-OwnedProcess $run.web
        Stop-OwnedProcess $run.embedder
        Stop-OwnedProcess $run.ollama
        $run = @{ web = $null; ollama = $null; embedder = $null }
        Save-Run
        Write-Host 'CodeAtlas stopped.'
        return
    }

    $webPort = 8000
    $ollamaPort = 11434
    $embeddingPort = 8765
    if ($config.webPort) { $webPort = [int]$config.webPort }
    if ($config.ollamaPort) { $ollamaPort = [int]$config.ollamaPort }
    if ($config.embeddingPort) { $embeddingPort = [int]$config.embeddingPort }
    foreach ($port in @($webPort, $ollamaPort, $embeddingPort)) {
        if ($port -lt 1 -or $port -gt 65535) { throw "Invalid local port: $port" }
    }
    if ($webPort -eq $ollamaPort -or $webPort -eq $embeddingPort) {
        throw 'CodeAtlas webPort must differ from ollamaPort and embeddingPort.'
    }

    $webUrl = "http://127.0.0.1:$webPort"
    $ollamaUrl = "http://127.0.0.1:$ollamaPort"
    $embeddingUrl = "http://127.0.0.1:$embeddingPort"
    $runningWeb = Get-LocalJson "$webUrl/health"
    if ($runningWeb -and -not (Get-OwnedProcess $run.web)) {
        throw "Port $webPort is already serving another process. Stop it or set webPort in $configPath."
    }

    $startedWeb = $null
    $startedOllama = $null
    $startedEmbedder = $null
    try {
        # Resolve chat backend: cloud OpenAI-compatible (e.g. BigModel) if configured,
        # otherwise fall back to local Ollama Qwen 7B.
        $chatProvider = ''
        if ($config.chatProvider) { $chatProvider = [string]$config.chatProvider }
        elseif ($env:CODEATLAS_CHAT_PROVIDER) { $chatProvider = $env:CODEATLAS_CHAT_PROVIDER }

        $chatApiKey = ''
        if ($config.chatApiKey) {
            $chatApiKey = ([string]$config.chatApiKey).Trim()
        } elseif ($config.chatApiKeyFile) {
            $keyFile = Resolve-ProjectPath ([string]$config.chatApiKeyFile)
            if (-not (Test-Path -LiteralPath $keyFile)) {
                throw "Configured chatApiKeyFile was not found: $keyFile"
            }
            $chatApiKey = ((Get-Content -LiteralPath $keyFile -Encoding UTF8 | Select-Object -First 1) -as [string]).Trim()
        } elseif ($env:CODEATLAS_CHAT_API_KEY -and $env:CODEATLAS_CHAT_API_KEY -ne 'ollama') {
            $chatApiKey = $env:CODEATLAS_CHAT_API_KEY.Trim()
        } elseif ($env:BIGMODEL_API_KEY) {
            $chatApiKey = $env:BIGMODEL_API_KEY.Trim()
        } elseif ($env:ZHIPU_API_KEY) {
            $chatApiKey = $env:ZHIPU_API_KEY.Trim()
        }

        if (-not $chatProvider) {
            $chatProvider = if ($chatApiKey) { 'openai' } else { 'ollama' }
        }
        $chatProvider = $chatProvider.ToLowerInvariant()
        $useCloudChat = $chatProvider -eq 'openai'

        $chatBaseUrl = if ($config.chatBaseUrl) {
            [string]$config.chatBaseUrl
        } elseif ($env:CODEATLAS_CHAT_BASE_URL) {
            $env:CODEATLAS_CHAT_BASE_URL
        } elseif ($useCloudChat) {
            'https://open.bigmodel.cn/api/paas/v4'
        } else {
            "$ollamaUrl/v1"
        }

        $chatModel = if ($config.chatModel) {
            [string]$config.chatModel
        } elseif ($env:CODEATLAS_CHAT_MODEL) {
            $env:CODEATLAS_CHAT_MODEL
        } elseif ($useCloudChat) {
            'glm-5.3-flashx'
        } else {
            'qwen2.5:7b-instruct'
        }

        if ($useCloudChat -and -not $chatApiKey) {
            throw "Cloud chat provider '$chatProvider' requires chatApiKey / chatApiKeyFile in $configPath or BIGMODEL_API_KEY / CODEATLAS_CHAT_API_KEY."
        }
        if (-not $useCloudChat) {
            $chatApiKey = 'ollama'
        }

        $ollamaKeepAlive = if ($config.ollamaKeepAlive) {
            [string]$config.ollamaKeepAlive
        } elseif ($useCloudChat) {
            '10m'
        } else {
            '1m'
        }

        $embeddingBackend = if ($config.embeddingBackend) {
            ([string]$config.embeddingBackend).ToLowerInvariant()
        } else {
            'ollama'
        }
        $useCudaEmbedder = $embeddingBackend -in @('cuda-bge-m3', 'cuda-e5-small')
        $useE5Small = $embeddingBackend -eq 'cuda-e5-small'
        $needOllama = (-not $useCudaEmbedder) -or (-not $useCloudChat)

        $embeddingProvider = 'ollama'
        $embeddingModel = 'bge-m3'
        $embeddingBaseUrl = $ollamaUrl
        $embeddingApiKey = ''
        $embeddingQueryPrefix = ''
        $embeddingDocumentPrefix = ''

        if ($useCudaEmbedder) {
            $embedHealth = Get-LocalJson "$embeddingUrl/health"
            if ($null -eq $embedHealth) {
                $gpuPython = if ($config.gpuPython) {
                    Resolve-ProjectPath ([string]$config.gpuPython)
                } else {
                    'D:\anaconda\envs\python312\python.exe'
                }
                if (-not (Test-Path -LiteralPath $gpuPython)) {
                    throw "CUDA Python environment was not found at $gpuPython. Set gpuPython in $configPath."
                }
                $serveScript = Join-Path $project 'integrations\bge_m3\serve.py'
                $embedArgs = @('-B', $serveScript, '--port', "$embeddingPort")
                if ($useE5Small) {
                    $e5Dir = if ($config.e5ModelDir) {
                        Resolve-ProjectPath ([string]$config.e5ModelDir)
                    } elseif ($config.bgeModelDir) {
                        Resolve-ProjectPath ([string]$config.bgeModelDir)
                    } else {
                        throw "embeddingBackend 'cuda-e5-small' requires e5ModelDir in $configPath."
                    }
                    $embedArgs += @(
                        '--model-dir', $e5Dir,
                        '--model-id', 'multilingual-e5-small-l512',
                        '--pooling', 'mean',
                        '--max-length', $(if ($config.embeddingMaxLength) { [string]$config.embeddingMaxLength } else { '512' }),
                        '--batch-tokens', $(if ($config.embeddingBatchTokens) { [string]$config.embeddingBatchTokens } else { '16384' }),
                        '--max-batch-size', '64'
                    )
                } else {
                    if ($config.bgeModelDir) {
                        $embedArgs += @('--model-dir', (Resolve-ProjectPath ([string]$config.bgeModelDir)))
                    } elseif ($config.bgeCacheDir) {
                        $embedArgs += @('--cache-dir', (Resolve-ProjectPath ([string]$config.bgeCacheDir)))
                    } else {
                        throw "embeddingBackend 'cuda-bge-m3' requires bgeModelDir or bgeCacheDir in $configPath."
                    }
                    if ($config.embeddingMaxLength) { $embedArgs += @('--max-length', [string]$config.embeddingMaxLength) }
                    if ($config.embeddingBatchTokens) { $embedArgs += @('--batch-tokens', [string]$config.embeddingBatchTokens) }
                }
                $embedProc = Start-LocalProcess $gpuPython $embedArgs 'embedder'
                $startedEmbedder = Get-ProcessRecord $embedProc
                $run.embedder = $startedEmbedder
                Save-Run
                $embedHealth = Wait-LocalJson "$embeddingUrl/health" $embedProc 'embedder' 120
            }
            $embeddingProvider = 'openai'
            $embeddingModel = [string]$embedHealth.model
            $embeddingBaseUrl = "$embeddingUrl/v1"
            $embeddingApiKey = 'local'
            if ($useE5Small) {
                $embeddingQueryPrefix = 'query: '
                $embeddingDocumentPrefix = 'passage: '
            }
        }

        if ($needOllama) {
            $models = Get-LocalJson "$ollamaUrl/api/tags"
            if ($null -eq $models) {
                $ollama = (Get-Command ollama.exe -ErrorAction SilentlyContinue).Source
                if ($config.ollama) { $ollama = Resolve-ProjectPath $config.ollama }
                if (-not $ollama) { throw 'Ollama is not installed or is missing from PATH.' }
                if ($config.models) { $env:OLLAMA_MODELS = Resolve-ProjectPath $config.models }
                $env:OLLAMA_HOST = "127.0.0.1:$ollamaPort"
                $env:OLLAMA_KEEP_ALIVE = $ollamaKeepAlive
                $env:OLLAMA_FLASH_ATTENTION = '1'
                $env:OLLAMA_KV_CACHE_TYPE = 'q8_0'
                $process = Start-LocalProcess $ollama @('serve') 'ollama'
                $startedOllama = Get-ProcessRecord $process
                $run.ollama = $startedOllama
                Save-Run
                $models = Wait-LocalJson "$ollamaUrl/api/tags" $process 'ollama'
            }
            $names = @($models.models | ForEach-Object { $_.name })
            if (-not $useCudaEmbedder -and $names -notcontains 'bge-m3:latest' -and $names -notcontains 'bge-m3') {
                throw 'BGE-M3 is missing. Run ollama pull bge-m3 once before launching CodeAtlas.'
            }
            if (-not $useCloudChat -and $names -notcontains $chatModel -and $names -notcontains "${chatModel}:latest") {
                Write-Warning "Local chat model '$chatModel' is missing. Source search is available."
            }
        }

        if (-not $runningWeb) {
            $python = Join-Path $project '.venv\Scripts\python.exe'
            if ($config.python) { $python = Resolve-ProjectPath $config.python }
            if (-not (Test-Path -LiteralPath $python)) {
                throw "CodeAtlas Python environment was not found. Set python in $configPath or install the project in .venv."
            }
            $state = if ($config.state) {
                Resolve-ProjectPath $config.state
            } elseif ($useE5Small) {
                Join-Path $local 'local-workspace-e5'
            } elseif ($useCudaEmbedder) {
                Join-Path $local 'local-workspace-cuda'
            } else {
                Join-Path $local 'local-workspace'
            }

            $env:PYTHONPATH = Join-Path $project 'src'
            $env:CODEATLAS_STATE_DIR = $state
            $env:CODEATLAS_VECTOR_BACKEND = 'usearch'
            $env:CODEATLAS_EMBEDDING_PROVIDER = $embeddingProvider
            $env:CODEATLAS_EMBEDDING_MODEL = $embeddingModel
            $env:CODEATLAS_EMBEDDING_BASE_URL = $embeddingBaseUrl
            $env:CODEATLAS_EMBEDDING_API_KEY = $embeddingApiKey
            $env:CODEATLAS_EMBEDDING_QUERY_PREFIX = $embeddingQueryPrefix
            $env:CODEATLAS_EMBEDDING_DOCUMENT_PREFIX = $embeddingDocumentPrefix
            $env:CODEATLAS_CHAT_PROVIDER = $chatProvider
            $env:CODEATLAS_CHAT_MODEL = $chatModel
            $env:CODEATLAS_CHAT_BASE_URL = $chatBaseUrl
            $env:CODEATLAS_CHAT_COMPLETIONS_URL = if ($config.chatCompletionsUrl) { [string]$config.chatCompletionsUrl } else { '' }
            $env:CODEATLAS_CHAT_API_KEY = $chatApiKey
            if ($config.chatMaxTokens) {
                $env:CODEATLAS_CHAT_MAX_TOKENS = [string]$config.chatMaxTokens
            } elseif ($useCloudChat) {
                $env:CODEATLAS_CHAT_MAX_TOKENS = '6144'
            }
            if ($config.answerPromptStyle) { $env:CODEATLAS_ANSWER_PROMPT_STYLE = [string]$config.answerPromptStyle }
            if ($config.answerContextMaxChars) { $env:CODEATLAS_ANSWER_CONTEXT_MAX_CHARS = [string]$config.answerContextMaxChars }
            $env:CODEATLAS_ADAPTIVE_RETRIEVAL_ENABLED = 'false'
            $env:CODEATLAS_QUERY_REWRITE_ENABLED = 'false'
            $env:CODEATLAS_RETRIEVAL_GRAPH_ENABLED = 'false'
            $env:CODEATLAS_EXACT_NAVIGATION_ENABLED = 'true'
            $env:CODEATLAS_CALL_SOURCE_RERANK_ENABLED = 'true'
            $env:CODEATLAS_SCOPED_CALLS_ENABLED = 'true'
            $env:CODEATLAS_FOCUSED_EVIDENCE_ENABLED = 'true'
            $env:CODEATLAS_LEXICAL_MODULE_ANCHOR_ENABLED = 'true'

            $arguments = @('-B', '-m', 'codeatlas.cli', 'serve', '--host', '127.0.0.1', '--port', "$webPort")
            $process = Start-LocalProcess $python $arguments 'web'
            $startedWeb = Get-ProcessRecord $process
            $run.web = $startedWeb
            Save-Run
            Wait-LocalJson "$webUrl/health" $process 'web' | Out-Null
        }
    } catch {
        if ($startedWeb) {
            Stop-OwnedProcess $startedWeb
            $run.web = $null
        }
        if ($startedEmbedder) {
            Stop-OwnedProcess $startedEmbedder
            $run.embedder = $null
        }
        if ($startedOllama) {
            Stop-OwnedProcess $startedOllama
            $run.ollama = $null
        }
        Save-Run
        throw
    }

    Write-Host "CodeAtlas is ready at $webUrl (embedding: $embeddingBackend/$embeddingModel, chat: $chatProvider/$chatModel)"
    if (-not $NoBrowser) { Start-Process $webUrl }
} finally {
    $lock.Dispose()
}
