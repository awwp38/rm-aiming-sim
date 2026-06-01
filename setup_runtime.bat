@echo off
rem ============================================================
rem RoboMaster 自瞄仿真 - 运行时环境配置
rem ============================================================
rem 在 CLion 中运行程序前，先双击此脚本配置环境
rem 或在 CLion 的 Run Configuration 中添加环境变量

echo.
echo [RM-Aiming] 运行时环境配置
echo ============================

rem 检测 MinGW 路径
set MINGW_DIR=D:\CLion 2025.3.4\bin\mingw\bin
set BUILD_DIR=%~dp0build

if not exist "%MINGW_DIR%" (
    echo [错误] MinGW 目录不存在: %MINGW_DIR%
    echo 请检查 CLion 安装路径，或手动修改此脚本中的 MINGW_DIR 变量
    pause
    exit /b 1
)

echo [1/3] 检查 MinGW DLL...
if exist "%MINGW_DIR%\libssp-0.dll" (
    echo     libssp-0.dll ... OK
) else (
    echo     libssp-0.dll ... 未找到!
)

rem 需要复制到构建目录的关键 DLL
set MINGW_DLLS=libssp-0.dll libgcc_s_seh-1.dll libstdc++-6.dll libwinpthread-1.dll libgomp-1.dll libatomic-1.dll

echo [2/3] 复制 DLL 到构建目录: %BUILD_DIR%
if not exist "%BUILD_DIR%" mkdir "%BUILD_DIR%"

for %%d in (%MINGW_DLLS%) do (
    if exist "%MINGW_DIR%\%%d" (
        copy /Y "%MINGW_DIR%\%%d" "%BUILD_DIR%\%%d" >nul 2>&1
        echo     %%d
    )
)

echo [3/3] 配置 PATH 环境变量（当前会话）...
set "PATH=%MINGW_DIR%;%PATH%"
echo     PATH 已更新（仅当前命令窗口有效）

echo.
echo [完成] 环境配置完成！
echo.
echo 使用方式（选一种）：
echo.
echo 方式A - 命令行运行：
echo   cd /d %~dp0build
echo   %MINGW_DIR%
echo   set PATH=%%PATH%%;%%MINGW_DIR%%
echo   .\rm_aiming_main.exe
echo.
echo 方式B - CLion 配置：
echo   1. 打开 Run ^> Edit Configurations
echo   2. 选择 rm_aiming_main
echo   3. Environment: PATH=D:\CLion 2025.3.4\bin\mingw\bin;%%PATH%%
echo.
pause
