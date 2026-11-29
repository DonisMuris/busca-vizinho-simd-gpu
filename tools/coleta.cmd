@echo off
rem Coleta de uma sessao com o protocolo do estudo: turbo desligado durante a medicao e religado no fim.
rem Uso, na raiz do repositorio:
rem   tools\coleta.cmd <sessao>                  matriz principal + ablacao de R (n1) e contadores da GPU (ncu)
rem   tools\coleta.cmd <sessao> <plano> [csv]    um plano do sweep.py (main, ablation, n1, poda, ncu)
rem Retomar = rodar de novo com os mesmos argumentos: o que ja esta no CSV ou em results\prof e pulado.
rem Opcional: CONDA_BAT (caminho do conda.bat), CONDA_ENV (padrao busca-vizinho), NCU (caminho do ncu.bat).
setlocal
if "%~1"=="" (
  echo uso: tools\coleta.cmd ^<sessao^> [plano] [csv]
  exit /b 2
)
cd /d "%~dp0.."
if not defined CONDA_ENV set "CONDA_ENV=busca-vizinho"
if not defined CONDA_BAT for %%c in (conda.bat) do set "CONDA_BAT=%%~$PATH:c"
if not defined CONDA_BAT if exist "%USERPROFILE%\anaconda3\condabin\conda.bat" set "CONDA_BAT=%USERPROFILE%\anaconda3\condabin\conda.bat"
if not defined CONDA_BAT if exist "%USERPROFILE%\miniconda3\condabin\conda.bat" set "CONDA_BAT=%USERPROFILE%\miniconda3\condabin\conda.bat"
if not defined CONDA_BAT (
  echo conda.bat nao encontrado: defina CONDA_BAT
  exit /b 2
)
if not exist build\Release\bench.exe (
  echo build\Release\bench.exe nao encontrado: compile antes
  exit /b 2
)
if not exist runs mkdir runs
powercfg /setacvalueindex SCHEME_CURRENT SUB_PROCESSOR PROCTHROTTLEMAX 99
powercfg /setactive SCHEME_CURRENT
set "CSV=%~3"
if not defined CSV set "CSV=results\csv\bench.csv"
if "%~2"=="" (
  call :plano %1 n1
  call :plano %1 ncu
) else (
  call :plano %1 %2
)
powercfg /setacvalueindex SCHEME_CURRENT SUB_PROCESSOR PROCTHROTTLEMAX 100
powercfg /setactive SCHEME_CURRENT
exit /b 0

:plano
set "ID=coleta-%2-s%1"
echo START %date% %time% >> "runs\%ID%.log"
call "%CONDA_BAT%" run --no-capture-output -n %CONDA_ENV% python -I -u tools\sweep.py --id %ID% --plan %2 --session %1 --csv %CSV% >> "runs\%ID%.log" 2>&1
echo EXIT=%errorlevel% %date% %time% >> "runs\%ID%.log"
exit /b 0
