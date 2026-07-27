# Map Digitization Demo

Публичное интерактивное демо для проекта оцифровки советских геологических карт.

Сайт содержит:

- проверенный отчёт по accuracy-v4;
- интерактивное сравнение исходного скана с пятью результатами pipeline;
- управление слоем, прозрачностью и видимостью результата;
- выбор любого из 627 полигонов и просмотр provenance/raw JSON;
- просмотр `metrics.json` и OCR JSON;
- описание pipeline, технологий, ограничений и следующего эксперимента;
- скачивание готового GIS-пакета.

## Локальный запуск

```powershell
cd web
npm install
npm run dev
```

Откройте URL, напечатанный Next.js, обычно `http://localhost:3000`.

Production-проверка:

```powershell
npm run build
```

## Деплой на Vercel

Сначала выберите режим публикации:

- **Публичный production** — только после подтверждения прав на скан и производные данные.
- **Внутренняя демонстрация до clearance** — private GitHub-репозиторий, отдельный Preview Deployment и включённый **Settings → Deployment Protection → Standard Protection + Vercel Authentication**. Непубличная или «секретная» ссылка сама по себе не является защитой.

На Hobby-плане Standard Protection защищает preview/deployment URL, но production-домен остаётся публичным. Поэтому до clearance не используйте production-домен. Актуальные варианты защиты описаны в [документации Vercel](https://vercel.com/docs/deployment-protection).

После выбора безопасного режима:

1. Загрузите репозиторий в GitHub.
2. В Vercel выберите **Add New → Project** и импортируйте репозиторий.
3. Укажите **Root Directory**: `web`.
4. Framework Preset: **Next.js**.
5. Build Command: `npm run build`.
6. Нажмите **Deploy**.

Приложение не требует базы данных, API-ключей или обязательных environment variables. Vercel автоматически передаст production URL для корректной Open Graph-карточки.

## Демо-данные

Публичные файлы лежат в `public/data/l42`:

- `polygons.geojson` — итоговые Polygon/MultiPolygon;
- `boundary.geojson` — рамка листа;
- `lines.geojson` — диагностические линейные кандидаты;
- `ocr.json` — кандидаты распознанных индексов;
- `metrics.json` — проверенные QA-метрики;
- `raster.jpg` и `comparison.jpg` — демонстрационные изображения.
- `overlays/` — цветовая сегментация, полигональные и линейные кандидаты, ручные и OCR-якоря.

GIS-архив находится в `public/downloads/l42-gis-package.zip`.

## Важное ограничение публикации

Перед публичным production-деплоем необходимо подтвердить право на публикацию исходного скана GeoKniga и производных данных. Без clearance используйте private GitHub-репозиторий и защищённый Preview Deployment либо замените демонстрационный лист материалом с разрешённой лицензией.
