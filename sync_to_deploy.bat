@echo off
echo Syncing changes to deploy folder...
copy working_enhanced_app.py deploy\
copy ultimate_admission_system.py deploy\
copy ultimate_admission_system_part2.py deploy\
copy enhanced_features.py deploy\
copy requirements.txt deploy\
echo Sync complete! Now push to GitHub:
echo cd deploy
echo git add .
echo git commit -m "Updated features"
echo git push