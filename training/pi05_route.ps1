param([Parameter(Mandatory=$true)][string]$ContractFile)

$piReceipt = Get-Content -Raw -LiteralPath $ContractFile | ConvertFrom-Json
if ($piReceipt.model_contract.family -ne 'pi05' -or $piReceipt.artifact_identity -notmatch '^sha256:[0-9a-f]{64}$') {
    throw 'Expected the measured native Pi05 endpoint receipt'
}
. (Join-Path $PSScriptRoot '../outputs/candidate-serving/route.ps1')
$piRoute = ConvertFrom-Json $env:VOLO_VLA_CLIENT_COMMAND
$piRoute[-1] = 'cd ~/so101-teach-20261205/pi05 && HF_HUB_OFFLINE=1 PYTHONPATH=../candidate-serving/deps:vendor /opt/hack/venv/bin/python learned_client.py --stdio'
$env:VOLO_VLA_CLIENT_COMMAND = ConvertTo-Json -InputObject $piRoute -Compress
$endpoint = if ($piReceipt.endpoint) { $piReceipt.endpoint } else { 'tcp/127.0.0.1:17450' }
if ($endpoint -notin @('tcp/127.0.0.1:17450','tcp/127.0.0.1:17454')) { throw 'Unexpected PI0.5 loopback endpoint' }
$env:VOLO_VLA_ENDPOINT = $endpoint
$env:VOLO_VLA_DEPLOYMENT = 'pi05'
$env:VOLO_VLA_EXPECTED_ARTIFACT = $piReceipt.artifact_identity
$env:VOLO_VLA_UNIT_PROFILE = 'hqfang-molmoact2-so101-legacy-v1'
$env:VOLO_PI05_CONTRACT = (Resolve-Path -LiteralPath $ContractFile).Path
