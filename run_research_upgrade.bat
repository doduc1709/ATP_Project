@echo off
setlocal
cd /d %~dp0

set PY_CMD=python
if exist ".venv\Scripts\python.exe" set PY_CMD=.venv\Scripts\python.exe

echo [1/9] Feature engineering...
%PY_CMD% src\pipelines\07_feature_engineering.py || exit /b 1

echo [2/9] Feature selection...
%PY_CMD% src\pipelines\08_feature_selection.py || exit /b 1

echo [3/9] Time split...
%PY_CMD% src\pipelines\09_split_dataset.py || exit /b 1

echo [4/9] Train baseline models...
%PY_CMD% src\pipelines\10_train_models.py || exit /b 1

echo [5/9] Tune models...
%PY_CMD% src\pipelines\11_hyperparameter_tuning.py || exit /b 1

echo [6/9] Evaluate, explain and package final model...
%PY_CMD% src\pipelines\12_evaluate_models.py || exit /b 1
%PY_CMD% src\pipelines\13_explain_model.py || exit /b 1
%PY_CMD% src\pipelines\14_save_model.py || exit /b 1

echo [7/9] Research experiments...
%PY_CMD% src\pipelines\15_statistical_significance.py || exit /b 1
%PY_CMD% src\pipelines\17_backtest_roi.py || exit /b 1
%PY_CMD% src\pipelines\19_overfitting_analysis.py || exit /b 1
%PY_CMD% src\pipelines\20_odds_ablation.py || exit /b 1
%PY_CMD% src\pipelines\21_research_enhancements.py --calibration --ablation --walk-forward || exit /b 1

echo [8/9] Research audit & robustness...
%PY_CMD% src\pipelines\22_research_audit.py || exit /b 1
%PY_CMD% src\pipelines\23_robustness_analysis.py || exit /b 1

echo [9/9] Tests...
%PY_CMD% -m pytest -q
if errorlevel 1 exit /b 1

echo.
echo RESEARCH UPGRADE COMPLETE.
pause
