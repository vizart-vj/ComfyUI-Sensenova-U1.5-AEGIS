# ComfyUI SenseNova U1.5 AEGIS

![Пример workflow SenseNova U1.5 AEGIS](../ex.png)


Высокопроизводительные локальные ноды **SenseNova U1.5** для ComfyUI.

Возможности:

- загрузка локальной single-file модели **INT8 ConvRot**;
- AEGIS — гибридное размещение весов в VRAM и асинхронный prefetch;
- поддержка LoRA для SenseNova U1.5;
- Text-to-Image и multi-reference Image Edit;
- автоматический fallback FlashAttention → PyTorch SDPA;
- автоматическая подготовка runtime/зависимостей после перезапуска ComfyUI;
- веса модели автоматически не скачиваются.

> Проект рассчитан на финальную **SenseNova-U1.5-8B-MoT**, а не на старую Preview-версию.

## Пример workflow

Очищенный пример workflow находится здесь:

```text
examples/SenseNova-U1.5-AEGIS.json
```

После импорта подключите свои изображения. В workflow оставлены только универсальные имена рекомендованной модели и LoRA, без локальных путей и пользовательских файлов.


## Модели

### Рекомендуемый checkpoint для ComfyUI

**SenseNova-U1.5-8B-MoT-pruned-int8_convrot.safetensors**

Готовая INT8 ConvRot версия:

https://huggingface.co/joyfox/SenseNova-U1.5-8B-MoT-FP8

Положить файл сюда:

```text
ComfyUI/models/diffusion_models/
```

В том же репозитории есть BF16, scaled FP8 и конвертированная под ComfyUI 8-step LoRA.

### Официальная базовая модель

https://huggingface.co/sensenova/SenseNova-U1.5-8B-MoT

### Официальная 8-step LoRA

https://huggingface.co/sensenova/SenseNova-U1.5-8B-MoT-LoRAs

Официальное имя файла:

```text
SenseNova-U1.5-8B-MoT-LoRA-8step.safetensors
```

Для ComfyUI-конвертированной LoRA используйте папку:

```text
ComfyUI/models/loras/
```

Пример имени:

```text
SenseNova-U1.5-8B-MoT-LoRA-8step-ComfyUI.safetensors
```

## Быстрая установка

1. Скопировать полную папку ноды в:

```text
ComfyUI/custom_nodes/ComfyUI-SenseNova-U1.5-AEGIS/
```

2. Положить INT8 ConvRot модель в:

```text
ComfyUI/models/diffusion_models/
```

3. При необходимости положить 8-step LoRA в:

```text
ComfyUI/models/loras/
```

4. Перезапустить ComfyUI.

При старте нода сама проверяет и подготавливает runtime и вспомогательные Python-зависимости. **Веса SenseNova автоматически не скачиваются.**

При установке через ComfyUI Manager достаточно установить ноду, перезапустить ComfyUI и вручную положить модель/LoRA в указанные выше папки.

## Ноды

- **SenseNova U1.5 AEGIS Loader**
- **SenseNova U1.5 LoRA Loader**
- **SenseNova U1.5 Text to Image**
- **SenseNova U1.5 Image Edit**

В `Image Edit` можно динамически добавлять несколько референсных изображений.

## Рекомендуемые настройки

### Максимальное качество без LoRA

```text
steps:          50
cfg:            4.0
cfg_norm:       none
timestep_shift: 3.0
LoRA:           выключена
```

### Быстрый Text-to-Image с официальной 8-step LoRA

```text
steps:          8
cfg:            1.0
cfg_norm:       none
timestep_shift: 3.0
LoRA strength:  1.0
```

Для подстройки результата можно пробовать `LoRA strength 0.90–1.00`, но `1.0` соответствует целевому режиму дистиллированной LoRA.

> Официальная 8-step LoRA выпущена для **Text-to-Image**. Использование её для Image Edit пока лучше считать экспериментальным.

### Image Edit без LoRA

```text
steps:          50
cfg:            4.0
image_cfg:      1.0
cfg_norm:       none
timestep_shift: 3.0
```

## Выгрузка модели и RAM

Начиная с предыдущих dev-сборках базовый runtime и LoRA-ветки используют один общий тяжёлый core.

- LoRA-нода больше не удерживает отдельную сильную ссылку на всю модель.
- В ComfyUI регистрируется один lifecycle-объект на общий core.
- **Unload models** освобождает `model` и `tokenizer` сразу для базовой и всех LoRA-веток.
- При следующем запуске workflow локальный checkpoint автоматически загружается заново.

Это особенно важно для систем с 32–64 GB RAM, где CPU-side offload весов занимает
десятки гигабайт.


## Режимы VRAM

### `aegis` — рекомендуется

Гибридное размещение весов на GPU с асинхронным prefetch.

Текущий профиль:

```text
prefetch:           4
VRAM fraction:      0.94
headroom:           2 GiB
activation reserve: 3 GiB
```

### `balanced`

Меньше резидентных весов и более низкое потребление VRAM.

### `low`

Максимальный offload для видеокарт с небольшим объёмом VRAM.

### `full`

Вся модель переносится на GPU и на обычных видеокартах может привести к OOM.

## Важно

- Loader работает **только с локальным checkpoint**.
- `attention=auto` автоматически переключается на PyTorch SDPA, если FlashAttention отсутствует или работает некорректно.
- INT8 ConvRot checkpoint загружается напрямую в meta-model без лишней полной BF16-копии.
- AEGIS по возможности оставляет generation-веса в VRAM, уменьшая CPU ↔ GPU transfers.

## Официальные ссылки

SenseNova-U1 / U1.5:

https://github.com/OpenSenseNova/SenseNova-U1

Официальная интеграция ComfyUI:

https://github.com/OpenSenseNova/ComfyUI-SenseNova-U1

Best Practices / Cookbook для U1.5:

https://github.com/OpenSenseNova/SenseNova-U1/blob/main/docs/u1.5_best_practices.md

## Нативный lifecycle памяти ComfyUI

Начиная с предыдущих dev-сборках SenseNova больше не хранит модель в собственном глобальном
registry.

```text
output cache ComfyUI
    ├── base runtime ─┐
    └── LoRA runtime ─┤
                      └── общий core
                          ├── model
                          └── tokenizer
```

- Base и LoRA используют один core и один ModelPatcher.
- **Unload models** очищает тяжёлые `model` / `tokenizer`.
- Лёгкий runtime может остаться в cache и лениво перезагрузить модель при новом RUN.
- **Free Model & Cache** дополнительно очищает output cache, поэтому исчезают
  runtime views и последняя ссылка на общий core.
- Глобального `_ACTIVE_CORES`, middleware `/free` и monkey-patch функций ComfyUI нет.

