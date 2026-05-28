#!/bin/bash
# AI Video Auto-Editor — двойной клик для запуска приложения.
#
# Первый запуск: проверяет Python и FFmpeg, создаёт виртуальное
# окружение и ставит зависимости (3-5 минут).
# Последующие запуски: просто стартует приложение (2-3 секунды).

set -e

# Идём в папку, где лежит этот .command файл — иначе относительные
# пути ниже не сработают, если кликнуть из Finder откуда-то ещё.
cd "$(dirname "$0")"

echo ""
echo "🎬  AI Video Auto-Editor"
echo "========================"
echo ""

# -------------------------------------------------------------------
# Первый запуск — нет .venv → проводим установку
# -------------------------------------------------------------------
if [ ! -d ".venv" ]; then
    echo "📦  Первый запуск — устанавливаю окружение."
    echo ""

    # --- Python ---------------------------------------------------
    PYTHON_BIN=""
    if command -v python3.11 &>/dev/null; then
        PYTHON_BIN="python3.11"
    elif command -v python3.12 &>/dev/null; then
        PYTHON_BIN="python3.12"
    elif command -v python3 &>/dev/null; then
        PYTHON_BIN="python3"
    fi

    if [ -z "$PYTHON_BIN" ]; then
        echo "❌  Python 3.10+ не найден."
        echo ""
        echo "Поставь Python через Homebrew:"
        echo "    /bin/bash -c \"\$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)\""
        echo "    brew install python@3.11"
        echo ""
        echo "Или скачай с https://www.python.org/downloads/"
        echo ""
        read -p "Нажми Enter, чтобы закрыть это окно..."
        exit 1
    fi
    echo "✓  Нашёл $PYTHON_BIN"

    # --- FFmpeg ---------------------------------------------------
    if ! command -v ffmpeg &>/dev/null; then
        echo ""
        echo "❌  FFmpeg не найден."
        echo ""
        echo "Поставь FFmpeg через Homebrew:"
        echo "    brew install ffmpeg"
        echo ""
        echo "Если Homebrew не установлен, сначала:"
        echo "    /bin/bash -c \"\$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)\""
        echo ""
        read -p "Нажми Enter, чтобы закрыть это окно..."
        exit 1
    fi
    echo "✓  Нашёл FFmpeg"

    # --- Виртуальное окружение -----------------------------------
    echo ""
    echo "🐍  Создаю виртуальное окружение Python…"
    $PYTHON_BIN -m venv .venv

    # shellcheck source=/dev/null
    source .venv/bin/activate

    echo "⬆️   Обновляю pip…"
    pip install --upgrade pip --quiet

    echo "📦  Ставлю зависимости (это может занять 3-5 минут)…"
    pip install -r requirements.txt

    echo ""
    echo "✅  Установка завершена!"
    echo ""
fi

# -------------------------------------------------------------------
# Запуск приложения
# -------------------------------------------------------------------
# shellcheck source=/dev/null
source .venv/bin/activate

echo "🚀  Запускаю приложение…"
echo "    (Окно откроется через несколько секунд.)"
echo ""

python launcher.py

echo ""
echo "👋  Приложение закрыто."
# Не закрываем окно сразу, чтобы пользователь увидел итоговый лог
# или возможную ошибку.
sleep 2
