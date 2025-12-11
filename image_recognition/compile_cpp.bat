@echo off
echo Компиляция C++ программы для распознавания изображений...
echo.

REM Проверяем наличие компилятора
where g++ >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo ═══════════════════════════════════════════════════════
    echo   ОШИБКА: g++ не найден!
    echo ═══════════════════════════════════════════════════════
    echo.
    echo ВАЖНО: Вы скачали ИСХОДНЫЙ КОД MinGW-w64, а нужен ГОТОВЫЙ компилятор!
    echo.
    echo БЫСТРАЯ УСТАНОВКА (2 минуты):
    echo.
    echo 1. Перейдите на: https://winlibs.com/
    echo.
    echo 2. Скачайте: "GCC 13.2.0 + MinGW-w64 UCRT runtime" (.zip)
    echo.
    echo 3. Распакуйте в C:\mingw64
    echo.
    echo 4. Добавьте C:\mingw64\bin в PATH:
    echo    Win + R → sysdm.cpl → Дополнительно → Переменные среды
    echo    → Path → Изменить → Создать → C:\mingw64\bin
    echo.
    echo 5. Перезапустите командную строку
    echo.
    echo 6. Запустите этот скрипт снова
    echo.
    echo ═══════════════════════════════════════════════════════
    echo.
    echo ПОДРОБНАЯ ИНСТРУКЦИЯ: см. БЫСТРАЯ_УСТАНОВКА_MINGW.txt
    echo.
    echo ПРИМЕЧАНИЕ: Если не хотите устанавливать C++, 
    echo             используйте Python версию (она уже работает).
    echo.
    pause
    exit /b 1
)

echo Компилируем recognize.cpp...
g++ -std=c++11 -O2 -o recognize.exe recognize.cpp

if %ERRORLEVEL% EQU 0 (
    echo.
    echo УСПЕХ! Программа скомпилирована: recognize.exe
    echo.
) else (
    echo.
    echo ОШИБКА компиляции!
    echo.
    pause
    exit /b 1
)

pause

