::This file is fully AI generated, using DeepSeek V4.1 Flash 1017
@echo off
setlocal enabledelayedexpansion

set PY=C:\Users\gabri\anaconda3\envs\pdetr\python.exe

set STEPS=%1
if "%STEPS%"=="" set STEPS=400

set DATASET=%4
if "%DATASET%"=="" set DATASET=shearflow

set DS=%2
if "%DS%"=="" (
    set DS=1
    if /i "%DATASET%"=="euler" set DS=2
)

set SEED=%3
if "%SEED%"=="" set SEED=0

if /i "%DATASET%"=="euler" goto euler
if /i "%DATASET%"=="shearflow" goto shearflow

echo unknown dataset "%DATASET%": use shearflow or euler
exit /b 2

:shearflow
set TRAINER=code\training\train_finetune_shearflow.py
set STEMS=ft_sc ft_sc_scratch ft_mc_scratch ft_mc
goto run

:euler
set TRAINER=code\training\train_finetune_euler.py
set STEMS=euler_ft_sc_seed%SEED% euler_ft_sc_scratch_seed%SEED% euler_ft_mc_scratch_seed%SEED% euler_ft_mc_seed%SEED%

:run
set LOG=logs\run_all_%DATASET%_seed%SEED%_ds%DS%.log
set FAILED=

echo === run_all: dataset=%DATASET% steps=%STEPS% downsample=%DS% seed=%SEED% ===
echo log: %LOG%
echo === run_all: dataset=%DATASET% steps=%STEPS% downsample=%DS% seed=%SEED% === > "%LOG%"

for %%C in (sc-pretrained sc-scratch mc-scratch mc-pretrained) do (
    echo.
    echo --- %%C ---
    echo --- %%C --- >> "%LOG%"
    "%PY%" %TRAINER% --configuration %%C --steps %STEPS% --accum 4 --seed %SEED% --downsample %DS% >> "%LOG%" 2>&1
    if errorlevel 1 (
        echo FAILED %%C
        echo FAILED %%C >> "%LOG%"
        set FAILED=!FAILED! %%C
    ) else (
        echo ok %%C
    )
)

echo.
echo === numbers ===
"%PY%" -c "import json,os;[print('{:28} {:.4f}  ds={}  seed={}'.format(s, d['nrmse_first_20'], d.get('downsample','?'), d.get('seed','?'))) for s in '%STEMS%'.split() if os.path.exists('results/'+s+'.json') for d in [json.load(open('results/'+s+'.json',encoding='utf-8'))]]"

if not "!FAILED!"=="" (
    echo.
    echo FAILED:!FAILED!
    exit /b 1
)
echo all four completed
