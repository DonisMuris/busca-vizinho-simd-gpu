# Gera results/env.txt com o ambiente do experimento (rodar de novo a cada sessao de coleta).
# Uso: powershell -NoProfile -ExecutionPolicy Bypass -File tools\env.ps1 [-Out results\env.txt]
param([string]$Out = "results\env.txt")
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$L = New-Object System.Collections.Generic.List[string]
function Add([string]$s) { $L.Add($s) }
function Sec([string]$s) { $L.Add(""); $L.Add("## $s") }
function Run([scriptblock]$b) { try { (& $b 2>&1 | Out-String).Trim() } catch { "ERRO: $_" } }

Add "# env.txt - gerado por tools/env.ps1 em $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss zzz')"
Add "host: $env:COMPUTERNAME"
$dirty = if (git status --porcelain --untracked-files=no) { "(arvore suja)" } else { "(arvore limpa)" }
Add "git: $(Run { git rev-parse --short HEAD }) $dirty"

Sec "SO"
$os = Get-CimInstance Win32_OperatingSystem
Add "$($os.Caption) $($os.Version) build $($os.BuildNumber)"

Sec "CPU / RAM"
$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
Add ("{0} | {1} nucleos / {2} threads | max {3} MHz | L2 {4} KB | L3 {5} KB" -f $cpu.Name.Trim(),
     $cpu.NumberOfCores, $cpu.NumberOfLogicalProcessors, $cpu.MaxClockSpeed, $cpu.L2CacheSize, $cpu.L3CacheSize)
$cs = Get-CimInstance Win32_ComputerSystem
$mods = (Get-CimInstance Win32_PhysicalMemory | ForEach-Object {
  "{0}GB@{1}MT/s" -f [math]::Round($_.Capacity / 1GB), $_.ConfiguredClockSpeed }) -join ", "
Add ("RAM: {0:N1} GiB; modulos: {1}" -f ($cs.TotalPhysicalMemory / 1GB), $mods)

Sec "GPU"
Add (Run { nvidia-smi --query-gpu=name,driver_version,driver_model.current,memory.total,pcie.link.gen.max,pcie.link.width.max,clocks.max.sm,clocks.max.mem --format=csv })

Sec "Toolchain"
$cxx = Get-ChildItem build\CMakeFiles\*\CMakeCXXCompiler.cmake -ErrorAction SilentlyContinue | Select-Object -First 1
$cu = Get-ChildItem build\CMakeFiles\*\CMakeCUDACompiler.cmake -ErrorAction SilentlyContinue | Select-Object -First 1
foreach ($f in @($cxx, $cu)) {
  if ($f) {
    Get-Content $f.FullName | Select-String -Pattern 'set\(CMAKE_(CXX|CUDA)_(COMPILER|COMPILER_VERSION|HOST_COMPILER) ' |
      ForEach-Object { Add $_.Line.Trim() }
  }
}
Add "nvcc: $(Run { nvcc --version | Select-String 'release' })"
$cmakeCmd = (Get-Content build\CMakeCache.txt -ErrorAction SilentlyContinue | Select-String '^CMAKE_COMMAND:INTERNAL=') -replace '^CMAKE_COMMAND:INTERNAL=', ''
if ($cmakeCmd) { Add "cmake: $(Run { & $cmakeCmd --version | Select-Object -First 1 })" }
$gen = (Get-Content build\CMakeCache.txt -ErrorAction SilentlyContinue | Select-String '^CMAKE_GENERATOR:INTERNAL=') -replace '^CMAKE_GENERATOR:INTERNAL=', ''
Add "cmake generator: $gen"
$ncu = Get-ChildItem "C:\Program Files\NVIDIA Corporation\Nsight Compute*\ncu.bat" -ErrorAction SilentlyContinue | Select-Object -Last 1
if ($ncu) { Add "ncu: $(Run { & $ncu.FullName --version | Select-String 'Version' })" } else { Add "ncu: nao encontrado" }
$uprof = Get-ChildItem "$env:ProgramFiles\AMD\AMDuProf*\bin\AMDuProfCLI.exe" -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $uprof) { $c = Get-Command AMDuProfCLI.exe -ErrorAction SilentlyContinue; if ($c) { $uprof = Get-Item $c.Source } }
if ($uprof) {
  Add "uProf: $(Run { & $uprof.FullName --version | Select-Object -First 3 })"
  Add (Run { & $uprof.FullName info --system | Select-String 'Core PMC|L3 PMC|IBS  |EBP Supported|Hypervisor Enabled' |
             ForEach-Object { $_.Line.Trim() -replace '\s+', ' ' } })
  $wsl = (wsl.exe -l -q 2>$null | Out-String) -replace "`0", ''
  Add "WSL2 distros: $(($wsl -split '\r?\n' | Where-Object { $_.Trim() }) -join ', ') (WSL2 ativo -> AMDuProfCLI so TBP; contadores via AMDuProfPcm)"
} else { Add "uProf: nao instalado" }
# Ambiente conda: $env:CONDA_ENV, ou o ativo (conda run), ou o nome do environment.yml.
$envName = if ($env:CONDA_ENV) { $env:CONDA_ENV } elseif ($env:CONDA_DEFAULT_ENV -and $env:CONDA_DEFAULT_ENV -ne 'base') { $env:CONDA_DEFAULT_ENV } else { 'busca-vizinho' }
Add "python (env $envName): $((conda run -n $envName python -I -c "import sys, importlib.metadata as m; print(sys.version.split()[0], *[p + ' ' + m.version(p) for p in ('numpy', 'pandas', 'matplotlib')])" 2>$null | Out-String).Trim())"

Sec "Energia / seguranca"
Add (Run { powercfg /getactivescheme })
$hex = @(powercfg /query SCHEME_CURRENT SUB_PROCESSOR PROCTHROTTLEMAX | Select-String ':\s*0x[0-9a-fA-F]+\s*$' |
         ForEach-Object { [Convert]::ToInt32(($_.Line -replace '.*0x', ''), 16) })
if ($hex.Count -ge 2) { Add "PROCTHROTTLEMAX AC=$($hex[-2])% DC=$($hex[-1])% (99 = turbo desligado)" }
try {
  $dg = Get-CimInstance -Namespace root\Microsoft\Windows\DeviceGuard -ClassName Win32_DeviceGuard -ErrorAction Stop
  Add ("VBS status={0} (0=off 1=habilitado 2=rodando); servicos rodando={1} (1=Credential Guard 2=HVCI)" -f
       $dg.VirtualizationBasedSecurityStatus, ($dg.SecurityServicesRunning -join ','))
} catch { Add "VBS: ERRO $_" }
Add "hypervisor presente: $($cs.HypervisorPresent)"

$dir = Split-Path -Parent $Out
if ($dir) { New-Item -ItemType Directory -Force $dir | Out-Null }
$full = Join-Path $root $Out
[IO.File]::WriteAllLines("$full.tmp", $L, (New-Object Text.UTF8Encoding $false))
Move-Item -Force "$full.tmp" $full
Write-Output "ok: $full"
