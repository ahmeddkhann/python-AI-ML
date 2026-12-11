from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

@app.get("/")
async def root ():
    return{"message": "hello"}


@app.get("/addition")
async def addition():
    a = 5
    b = 4
    c = a + b
    return {"message":f"the addition of the two numbers is {c}"}

@app.post("/subtraction")
async def subtraction(x:int, y:int):
    z = x-y
    return {"message": f"the subtraction of the two numbers that you provided is {z}"}    


class Numbers (BaseModel):
    x: int
    y: int

@app.post("/multiplication")
async def root (numbers: Numbers):
    result = numbers.x * numbers.y
    return {"message": f"the multiplication of the two numbers you provided is {result}"}    