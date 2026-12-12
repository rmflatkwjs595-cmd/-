# 나만의 주식 애널리스트 — 웹 · PWA · 안드로이드 앱

국내 주식 시장 브리핑, 타점별 AI 추천, 종목 상세 분석(차트·수급·패턴·MLP·뉴스)을 보여 주는
Flask 백엔드 + 단일 페이지 웹앱입니다. 같은 서버가 **PWA(홈 화면 설치)** 로도 동작하고,
`android/`의 WebView 앱을 빌드하면 **APK**가 나옵니다.

## 구성

| 경로 | 설명 |
|---|---|
| `index.html` | 화면 전체(단일 페이지). `/`에서 서빙 |
| `app.py` | Flask API + `/`, `/manifest.json`, `/sw.js`, `/icon-192.png`, `/icon-512.png` |
| `analyst.py`, `build_db.py`, `ml_model.py`, `sectors.py` | 분석·DB·MLP·섹터 로직 |
| `analyst.db` | 분석 결과 SQLite 스냅숏(약 38MB) |
| `Dockerfile`, `Procfile` | Render 등 배포용 (gunicorn, `$PORT` 사용) |
| `android/` | WebView 앱 Gradle 프로젝트 |
| `.github/workflows/build-apk.yml` | APK 클라우드 빌드 (workflow_dispatch, `app_url` 입력) |

## 웹 / PWA

```bash
pip install -r requirements.txt
gunicorn app:app --bind 0.0.0.0:10000 --workers 1 --threads 4 --timeout 120
```

- `/` 화면, `/api/load`, `/api/stock/<코드>`, `/api/search`, `/api/recs`, `/api/health`
- `/manifest.json`(standalone, 테마 `#0b0f17`, 아이콘 192/512), `/sw.js`(fetch pass-through)
- 아이콘 재생성: `python3 tools/make_icons.py`

### Render

Docker 환경으로 배포하면 `Dockerfile`을 그대로 사용합니다. `PORT`는 Render가 주입합니다.
무료 플랜은 일정 시간 미사용 시 잠들어 첫 접속이 느릴 수 있습니다.

## 안드로이드 APK

```bash
cd android
./gradlew assembleDebug                                   # 기본 주소로 빌드
./gradlew assembleDebug -PAPP_URL=https://내주소.onrender.com   # 배포 주소로 빌드
# 결과: android/app/build/outputs/apk/debug/app-debug.apk
```

- 앱은 `BuildConfig.APP_URL` 한 주소만 불러오는 전체 화면 WebView입니다.
- 같은 도메인 링크는 앱 안에서, 외부 링크는 기본 브라우저로 엽니다. 뒤로가기는 웹 히스토리.
- 화면이 열리지 않으면 앱 안에서 **서버 주소 변경**으로 다른 주소를 넣을 수 있습니다(기기에 저장).
- 디버그 서명 키는 `android/keystore/debug.keystore`에 자동 생성됩니다(커밋하지 않음).
- GitHub Actions(`build-apk.yml`)에서도 빌드해 아티팩트로 받을 수 있습니다:
  `gh workflow run build-apk.yml -f app_url=https://내주소.onrender.com`
