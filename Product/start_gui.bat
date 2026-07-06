@echo off
rem Double-click launcher for the CFRTP SPIF Evaluator GUI on Windows.
rem Uses the "py" launcher when available, otherwise falls back to "python".
cd /d "%~dp0"
where py >nul 2>nul
if %errorlevel%==0 (
    py -3 gui.py
) else (
    python gui.py
)
if errorlevel 1 pause
