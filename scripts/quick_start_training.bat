@echo off
chcp 65001 >nul
:: ==============================================================================
:: RoboMaster YOLOv8 训练快速启动脚本 (Windows)
:: ==============================================================================
::
:: 使用方法:
::   1. 数据准备（首次）：
::      python scripts\prepare_dataset.py --src "C:\Users\PC\Desktop\RM_Photos"
::
::   2. 标注完成后，训练：
::      scripts\quick_start_training.bat
:: ==============================================================================

setlocal enabledelayedexpansion

set "SCRIPT_DIR=%~dp0"
set "PROJECT_ROOT=%SCRIPT_DIR%.."
set "DATASET_CONFIG=%PROJECT_ROOT%\data\dataset\armor.yaml"

echo ==============================================
echo   RoboMaster YOLOv8 训练启动
echo ==============================================
echo   项目根目录: %PROJECT_ROOT%
echo   数据集配置: %DATASET_CONFIG%
echo ==============================================

:: 检查数据集是否存在
if not exist "%DATASET_CONFIG%" (
    echo ❌ 数据集配置文件不存在: %DATASET_CONFIG%
    echo.
    echo 请先运行数据准备脚本：
    echo   python scripts\prepare_dataset.py --src "照片文件夹路径"
    pause
    exit /b 1
)

:: 检查 PyTorch GPU
python -c "import torch; print('✅ GPU可用: ' + torch.cuda.get_device_name(0)) if torch.cuda.is_available() else print('⚠️  无GPU，将使用CPU训练（非常慢）')"

:: 运行训练
python "%PROJECT_ROOT%\scripts\train_yolo.py" ^
    --data "%DATASET_CONFIG%" ^
    --model yolov8s.pt ^
    --epochs 300 ^
    --batch 16 ^
    --imgsz 640 ^
    --device 0 ^
    --name armor_training ^
    --project runs/train

if errorlevel 1 (
    echo.
    echo ❌ 训练出错，请检查错误信息
    pause
)
