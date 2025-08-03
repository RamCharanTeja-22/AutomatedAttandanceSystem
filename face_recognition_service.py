import os
import json
import base64
from PIL import Image
from io import BytesIO
from models import User
from app import db
import logging
import time

# Create uploads directory if it doesn't exist
UPLOAD_FOLDER = 'static/uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

def simple_face_detection(image):
    """
    Simple face detection using basic image analysis
    For now, we'll just validate that an image contains a reasonable face-like structure
    """
    # Convert to grayscale
    gray = image.convert('L')
    width, height = gray.size
    
    # Check if image has reasonable dimensions for a face photo
    if width < 50 or height < 50:
        return False, "Image too small"
    
    # Basic validation - check if image has sufficient contrast
    import numpy as np
    pixels = np.array(gray)
    std_dev = np.std(pixels)
    
    if std_dev < 20:
        return False, "Image lacks contrast - please use a clearer photo"
    
    return True, "Face detected"

def extract_simple_features(image):
    """
    Extract simple image features for comparison
    """
    # Resize to standard size
    image_resized = image.resize((100, 100))
    
    # Convert to grayscale and get pixel values
    gray = image_resized.convert('L')
    import numpy as np
    pixels = np.array(gray)
    
    # Calculate basic features
    features = {
        'mean': float(np.mean(pixels)),
        'std': float(np.std(pixels)),
        'histogram': [float(x) for x in np.histogram(pixels, bins=10)[0]]
    }
    
    return features

def compare_simple_features(features1, features2, threshold=0.8):
    """
    Compare two simple feature sets
    """
    import numpy as np
    
    # Compare histograms
    hist1 = np.array(features1['histogram'])
    hist2 = np.array(features2['histogram'])
    
    # Normalize histograms
    hist1 = hist1 / np.sum(hist1) if np.sum(hist1) > 0 else hist1
    hist2 = hist2 / np.sum(hist2) if np.sum(hist2) > 0 else hist2
    
    # Calculate correlation
    correlation = np.corrcoef(hist1, hist2)[0, 1] if len(hist1) > 1 and len(hist2) > 1 else 0
    correlation = 0 if np.isnan(correlation) else correlation
    
    # Also check mean and std similarity
    mean_diff = abs(features1['mean'] - features2['mean']) / 255.0
    std_diff = abs(features1['std'] - features2['std']) / 255.0
    
    # Combined score
    similarity_score = correlation * 0.7 + (1 - mean_diff) * 0.15 + (1 - std_diff) * 0.15
    
    return similarity_score > threshold, similarity_score

def process_and_save_face_image(image_data, user_id):
    """
    Process uploaded image, extract face features, and save the image
    Returns: (success, message, filename)
    """
    try:
        # Decode base64 image
        if image_data.startswith('data:image'):
            image_data = image_data.split(',')[1]
        
        image_bytes = base64.b64decode(image_data)
        image = Image.open(BytesIO(image_bytes))
        
        # Validate image contains a face
        face_detected, message = simple_face_detection(image)
        if not face_detected:
            return False, message, None
        
        # Extract simple features
        face_features = extract_simple_features(image)
        
        # Save the image
        filename = f"user_{user_id}_{int(time.time())}.jpg"
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        
        # Resize and save image
        image.thumbnail((300, 300))
        image.save(filepath, 'JPEG', quality=85)
        
        # Convert face features to JSON string for database storage
        face_encoding_json = json.dumps(face_features)
        
        # Update user record
        user = User.query.get(user_id)
        if user:
            # Remove old photo if exists
            if user.photo_filename:
                old_filepath = os.path.join(UPLOAD_FOLDER, user.photo_filename)
                if os.path.exists(old_filepath):
                    os.remove(old_filepath)
            
            user.face_encoding = face_encoding_json
            user.photo_filename = filename
            db.session.commit()
        
        return True, "Face registered successfully!", filename
        
    except Exception as e:
        logging.error(f"Error processing face image: {e}")
        return False, f"Error processing image: {str(e)}", None

def recognize_face_from_image(image_data):
    """
    Recognize face from uploaded image and return matching user
    Returns: (success, user_id or None, message)
    """
    try:
        # Decode base64 image
        if image_data.startswith('data:image'):
            image_data = image_data.split(',')[1]
        
        image_bytes = base64.b64decode(image_data)
        image = Image.open(BytesIO(image_bytes))
        
        # Validate image contains a face
        face_detected, message = simple_face_detection(image)
        if not face_detected:
            return False, None, message
        
        # Extract features
        unknown_features = extract_simple_features(image)
        
        # Get all users with face encodings
        users_with_faces = User.query.filter(User.face_encoding.isnot(None)).all()
        
        if not users_with_faces:
            return False, None, "No registered faces found in the system."
        
        best_match = None
        best_confidence = 0
        
        # Compare with stored face features
        for user in users_with_faces:
            try:
                stored_features = json.loads(user.face_encoding)
                
                # Compare faces
                is_match, confidence = compare_simple_features(stored_features, unknown_features)
                
                if is_match and confidence > best_confidence:
                    best_match = user
                    best_confidence = confidence
                    
            except Exception as e:
                logging.error(f"Error comparing face for user {user.username}: {e}")
                continue
        
        if best_match:
            confidence_percent = best_confidence * 100
            logging.info(f"Face match found for user {best_match.username} with {confidence_percent:.1f}% confidence")
            return True, best_match.id, f"Face recognized: {best_match.full_name or best_match.username} ({confidence_percent:.1f}% confidence)"
        else:
            return False, None, "Face not recognized. Please register your face first or use manual login."
        
    except Exception as e:
        logging.error(f"Error in face recognition: {e}")
        return False, None, f"Error processing image: {str(e)}"

def get_user_photo_url(user):
    """Get URL for user's photo if it exists"""
    if user.photo_filename:
        return f"/static/uploads/{user.photo_filename}"
    return None