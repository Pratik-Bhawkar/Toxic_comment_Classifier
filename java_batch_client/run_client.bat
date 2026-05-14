@echo off
echo Compiling Java Batch Client...
javac BatchInferenceClient.java
if %errorlevel% neq 0 (
    echo Compilation failed.
    exit /b %errorlevel%
)
echo Compilation successful. Running client...
echo.
java BatchInferenceClient
pause
