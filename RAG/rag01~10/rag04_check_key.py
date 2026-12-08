import os

# API 키는 환경변수로 관리하며 값이나 일부 문자열을 출력하지 않습니다.
key = os.getenv("OPENAI_API_KEY")

if not key:
    print("OPENAI_API_KEY 환경변수가 설정되지 않았습니다.")
else:
    print("OPENAI_API_KEY 환경변수가 설정되어 있습니다.")
