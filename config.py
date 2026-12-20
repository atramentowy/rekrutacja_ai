FEATURES = ['EducationLevel', 'ExperienceYears', 'PreviousCompanies', 'InterviewScore', 'SkillScore', 'RecruitmentStrategy']
TARGET = 'HiringDecision'
LABELS = {0: 'Nie spełnia wymagań', 1: 'Spełnia wymagania'}
RANGES = {'EducationLevel': (1,4), 'ExperienceYears': (0,15), 'PreviousCompanies': (1,5), 'InterviewScore': (0,100), 'SkillScore': (0,100), 'RecruitmentStrategy': (1,3)}
