---
title: AI Plant Doctor API
sdk: docker
app_port: 7860
---

Backend API for AI Plant Doctor. ResNet18 remains the primary image classifier. If `GEMINI_API_KEY` is configured, Gemini provides an additional Vietnamese visual analysis in the `gemini` field returned by `/predict`.

## Environment variables
- `MODEL_ID` (optional): ResNet image-classification model ID. Defaults to the existing project setting.
- `GEMINI_API_KEY` (optional): Gemini API key. Configure this only in the hosting provider's server-side environment settings; never put it in frontend code or commit it to GitHub.
- `GEMINI_MODEL` (optional): defaults to `gemini-3.8-flash`.

Without `GEMINI_API_KEY`, `/predict` continues to work with ResNet18 and returns Gemini as disabled. A Gemini error does not stop the ResNet result.
