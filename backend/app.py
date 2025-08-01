# Backend API for skin disease diagnosis
# Uses FastAPI for image upload and prediction

from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image
import numpy as np
import uvicorn
import io
from predict import predict_image
import os

app = FastAPI()

# Allow frontend to connect
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert('RGB')
        # Save the image temporarily
        temp_path = 'temp_uploaded_image.jpg'
        image.save(temp_path)
        # Use the real model for prediction
        result = predict_image(temp_path)
        # Delete the temporary image
        os.remove(temp_path)
        return JSONResponse({"predicted_class": result})
    except Exception as e:
        return JSONResponse({"error": str(e)})


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
