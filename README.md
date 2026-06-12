# 빅데이터 과제 03 — 머신러닝 성능 향상을 위한 특성 공학 파이프라인

**데이터셋:** Titanic — Survived 이진 분류 (891 샘플, 9 변수, 수치형+범주형 혼합)

## 실행 방법

```bash
pip install -r requirements.txt
python titanic_pipeline.py     # 전체 파이프라인 실행 → outputs/ 에 결과 저장
python generate_report.py      # outputs/ 결과를 모아 report.pdf 생성
```

## 파일 구성

| 파일 | 설명 |
|---|---|
| `titanic_pipeline.py` | EDA → 특성공학 → 4종 실험 → FS → GridSearch → SHAP 전체 파이프라인 |
| `generate_report.py` | `outputs/` 결과를 종합한 PDF 보고서 자동 생성 |
| `outputs/` | 모든 시각화(png), 표(csv), 텍스트 결과 |
| `report.pdf` | 최종 제출 보고서 |

## 과제 요구 충족 매트릭스

| STEP | 요구 사항 | 구현 위치 |
|---|---|---|
| 01 | 데이터 로드/shape/컬럼 설명 | `load_data`, `step01_describe` |
| 02 | 결측치/이상치/시각화/상관/타겟분포 | `step02_eda` (histogram, boxplot, heatmap, countplot 4종) |
| 03-1 | 결측치 처리 2종+ 비교 | drop / mean / median / most_frequent (4종) |
| 03-2 | 인코딩 2종+ 비교 | LabelEncoder / OneHotEncoder |
| 03-3 | 스케일링 2종+ 비교 | None / Standard / MinMax / Robust (4종) |
| 03-4 | 파생 변수 2개+ | FamilySize, IsAlone, FarePerPerson, AgeGroup (4개) |
| 04 | 변수 선택 + 전/후 비교 | RF Importance + SelectKBest, `feature_selection_analysis` |
| 05 | 모델 2개+ 비교 | LogReg, RandomForest, XGBoost, LightGBM (4종) |
| 평가 | Acc/Prec/Rec/F1/ROC-AUC | `evaluate_model` 모두 산출 |
| 실험 | Base / Exp-1 / Exp-2 / Exp-3 표 | `step345_experiments` |

## 가산점 항목

- [x] **sklearn Pipeline 객체** — `ColumnTransformer + Pipeline`
- [x] **GridSearchCV** — XGBoost 하이퍼파라미터 튜닝
- [x] **SHAP 설명 가능성** — TreeExplainer + summary plot/bar plot
- [x] **Feature Importance 시각화 고도화** — RF importance top-15

## 주요 결과 (요약)

| 실험 | 평균 Accuracy | 평균 F1 | 평균 ROC-AUC |
|---|---|---|---|
| Base | 0.7797 | 0.7321 | 0.8591 |
| Exp-1 (mean/onehot/standard) | **0.8045** | **0.7379** | 0.8279 |
| Exp-2 (median/label/minmax + FS) | 0.8017 | 0.7341 | 0.8284 |
| Exp-3 (most_freq/onehot/robust + FS) | 0.7975 | 0.7282 | 0.8291 |

→ 파생 변수 + 적절한 전처리 결합 시 Base 대비 평균 정확도 +2.48%p 향상.
