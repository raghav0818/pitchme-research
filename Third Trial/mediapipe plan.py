import mediapipe as mp
import json

# 1. INITIALIZE THE EXPECTED JSON SCHEMA
# This perfectly matches the output Gemini 2.5 Pro used to generate, 
# ensuring we don't break the existing backend.
vision_analysis_output = {
    "postureAndBodyChanges": [],
    "facialExpression": [],
    "handGestures": [],
    "headDirectionAndMovements": [],
    "eyeMovements": [],
    "audioEvents": [],
    "otherEventsInVideo": [],
    "transcription": "" # Will be populated by Deepgram later[cite: 1]
}

# 2. SET UP STATE TRACKERS
# We need to know how long a user holds a pose to avoid flagging random movements.
crossed_arms_start_time = None
is_arms_crossed = False

# 3. PROCESS THE VIDEO FRAME BY FRAME (Edge Computing)
def process_video_stream(video_frames):
    global is_arms_crossed, crossed_arms_start_time
    
    for frame in video_frames:
        current_time = get_timestamp_in_MM_SS(frame) # e.g., "01:20"
        
        # MediaPipe extracts 3D coordinates for all joints/facial features[cite: 9]
        landmarks = mediapipe.process(frame)
        
        # If no person is detected, skip
        if not landmarks:
            continue
            
        # Extract specific X, Y coordinates we care about
        left_wrist_x = landmarks.LEFT_WRIST.x
        right_wrist_x = landmarks.RIGHT_WRIST.x
        left_shoulder_x = landmarks.LEFT_SHOULDER.x
        right_shoulder_x = landmarks.RIGHT_SHOULDER.x
        
        # ---------------------------------------------------------
        # THE HEURISTIC LOGIC (Replacing the VLM's "Guesswork")
        # ---------------------------------------------------------
        
        # Calculate the distance between the wrists
        distance_between_wrists = abs(left_wrist_x - right_wrist_x)
        
        # RULE: Category 2 Mistake (Closed Posture)
        # If wrists are very close together and located between the shoulders...
        if distance_between_wrists < THRESHOLD_CLOSE:
            
            # If this is the first frame they crossed their arms, start the timer
            if not is_arms_crossed:
                is_arms_crossed = True
                crossed_arms_start_time = current_time
                
        else:
            # If the wrists move apart, the posture is broken
            if is_arms_crossed:
                # Calculate how long they held it
                duration = calculate_duration(crossed_arms_start_time, current_time)
                
                # If they held it for more than 3 seconds, it's a sustained mistake!
                if duration >= 3_SECONDS:
                    # 4. APPEND TO OUR JSON SCHEMA
                    # We format this exactly how the LLM expects to read it[cite: 2]
                    event = {
                        "startTime": crossed_arms_start_time,
                        "endTime": current_time,
                        "label": "Crossed arms, closed posture indicating lack of openness"
                    }
                    vision_analysis_output["postureAndBodyChanges"].append(event)
                
                # Reset the tracker
                is_arms_crossed = False
                crossed_arms_start_time = None

    # 5. RETURN THE FINAL DATA
    # This cheap, lightweight text file is what gets sent to the SLM[cite: 1, 4]
    return json.dumps(vision_analysis_output)