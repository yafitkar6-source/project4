@echo off
chcp 65001 >nul
echo ========================================
echo יצירת ויזואליזציות ודוח מסכם
echo ========================================
echo.

python create_insights_visualizations.py
echo.
python generate_insights_report.py

echo.
echo ========================================
echo הניתוח הושלם בהצלחה!
echo ========================================
pause

