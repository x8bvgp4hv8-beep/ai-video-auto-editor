#!/bin/bash
# Двойной клик — упаковываем проект в zip, который можно скинуть брату.
#
# Что попадает в zip: весь код, README, .env.example, лаунчер.
# Что НЕ попадает: твоё .venv (брат соберёт своё), временные work/,
# samples/ с тяжёлыми видео, кэш pytest, твой собственный .env с ключом.

set -e
cd "$(dirname "$0")"

PROJECT_NAME="$(basename "$PWD")"
OUT_DIR="$(dirname "$PWD")"
OUT_FILE="$OUT_DIR/${PROJECT_NAME}_share.zip"

# Если старый zip уже есть — удалим, иначе zip будет докладывать в него.
rm -f "$OUT_FILE"

echo ""
echo "📦 Упаковываю $PROJECT_NAME для отправки…"
echo "    Выход → $OUT_FILE"
echo ""

# `cd ..` чтобы пути в zip начинались с имени папки, а не с "./"
cd ..

zip -r "$OUT_FILE" "$PROJECT_NAME" \
    -x "$PROJECT_NAME/.venv/*" \
    -x "$PROJECT_NAME/.venv" \
    -x "$PROJECT_NAME/work/*" \
    -x "$PROJECT_NAME/work" \
    -x "$PROJECT_NAME/samples/*.mp4" \
    -x "$PROJECT_NAME/samples/*.mov" \
    -x "$PROJECT_NAME/samples/*.mkv" \
    -x "$PROJECT_NAME/samples/*.wav" \
    -x "$PROJECT_NAME/.git/*" \
    -x "$PROJECT_NAME/.pytest_cache/*" \
    -x "$PROJECT_NAME/.env" \
    -x "$PROJECT_NAME/**/__pycache__/*" \
    -x "$PROJECT_NAME/**/.DS_Store" \
    -x "$PROJECT_NAME/.DS_Store"

SIZE=$(du -h "$OUT_FILE" | cut -f1)

echo ""
echo "✅ Готово!"
echo "   Размер: $SIZE"
echo "   Файл:   $OUT_FILE"
echo ""
echo "Теперь можно перетащить этот zip брату — через AirDrop,"
echo "iMessage, Google Drive, что угодно."
echo ""
read -p "Нажми Enter чтобы закрыть это окно..."
