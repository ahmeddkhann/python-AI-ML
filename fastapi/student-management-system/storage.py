import json
from pathlib import Path   

DATA_FILE = Path(__file__).with_name("students.json")

def read_students():
    with open(DATA_FILE, "r", encoding="utf-8") as file:
        return json.load(file)
    
def write_student(students):
    with open(DATA_FILE, "w", encoding="utf-8") as file:
        json.dump(students, file, indent=4)