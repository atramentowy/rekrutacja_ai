FEATURES = ['EducationLevel', 'ExperienceYears', 'PreviousCompanies', 'InterviewScore', 'SkillScore', 'RecruitmentStrategy']
TARGET = 'HiringDecision'
LABELS = {0: 'Nie zatrudniono', 1: 'Zatrudniono'}
RANGES = {'EducationLevel': (1,4), 'ExperienceYears': (0,15), 'PreviousCompanies': (1,5), 'InterviewScore': (0,100), 'SkillScore': (0,100), 'RecruitmentStrategy': (1,3)}
