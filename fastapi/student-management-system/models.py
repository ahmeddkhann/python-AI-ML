from pydantic import BaseModel, Field, EmailStr

class Student (BaseModel):
    id: int
    name: str
    age: int = Field(gt=0)
    gender: str
    email: EmailStr
    city: str
    department: str 
    gpa: float = Field (ge=0, le=4)
    enrollment_year: int
    
class StudentCreate(BaseModel):
    name: str
    age: int = Field(gt=0)
    gender: str
    email: EmailStr
    city: str
    department: str
    gpa: float = Field(ge=0, le=4)
    enrollment_year: int
    
class StudentUpdate(BaseModel):
    name: str | None = None
    age: int | None = Field (default=None, gt=0)
    gender: str | None = None 
    email: EmailStr | None = None 
    city: str | None = None 
    gpa: float | None = Field(default=None, ge=0)
    enrollment_year: int | None = None 
    