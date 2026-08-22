import cv2
import time

from video_input import get_video_source
from frame_processor import (process_frame, process_thermal_frame)


from detector import detect_objects

def main():
    """
    Main entry point of the CCTV AI surveillance system.

    This function:
    1. Gets the user's selected video source.
    2. Extracts the source and camera type.
    3. Opens the video using OpenCV.
    4. Continuously reads frames.
    5. Sends each frame to the appropriate
       processing pipeline.
    """

    # ==================================================
    # STEP 1: Get Video Source
    # ==================================================

    # Ask the user which video source to use

    # video_config gives:
    # source:
    #    -> Where does the frame come from?
    # type
    #   -> What kind of frame is it?
    video_config = get_video_source()


    # If get_video_source() returns None,
    # the user either selected Exit or entered
    # an invalid option.
    if video_config is None:

        print("\nExiting program...")
        return


    # ==================================================
    # STEP 2: Extract Configuration
    # ==================================================

    # "source" tells OpenCV WHERE the video comes from.
    #
    # Examples:
    #
    # 0
    #       → default webcam
    #
    # "../videos/test.mp4"
    #       → saved video
    #
    # "rtsp://..."
    #       → CCTV stream
    #
    # "thermal source"
    #       → thermal camera
    source = video_config["source"]

    # "camera_type" tells our AI pipeline
    # WHAT KIND OF IMAGE it is receiving.
    #
    # normal
    #       → RGB / visible-light camera
    # thermal
    #       → thermal camera
    camera_type = video_config["type"]


    print("\n----------------------------------------")
    print("Video source :", source)
    print("Camera type  :", camera_type)
    print("----------------------------------------")



    # ==================================================
    # STEP 3: Open Video Source
    # ==================================================

    # Open the selected video source. 
    # creates a connection to our video source.
    cap = cv2.VideoCapture(source)

    # Check whether OpenCV successfully opened it
    if not cap.isOpened():
        print("ERROR: Could not open video source.")
        return

    print("\nVideo source opened successfully.")
    print("Press Q to stop.\n")


    # ==================================================
    # STEP 4: Continuously Read Frames
    # ==================================================

    # Used for calculating the processing FPS.
    #
    # FPS tells us how many frames our complete AI
    # pipeline is processing every second.
    #
    # For example:
    #
    #     Camera input  → 30 FPS
    #     AI pipeline   → 18 FPS
    #
    # means our AI is currently processing 18 frames
    # per second.
    previous_time = time.time()


    while True:

      #  get frame -> process frame -> YOLO object detection + Tracking -> display frame -> get next    frame -> process frame

      # Processing involves: YOLO object detect -> tracking -> suspicious activity -> display


        # Read the next frame from the video.
        #
        # success:
        #     True  → frame was successfully received
        #     False → frame could not be received
        #
        # frame:
        #     The actual image/frame.
        success, frame = cap.read()

        # If a frame could not be read, stop processing.
        if not success:
            print("Could not read frame.")
            break


        # ==================================================
        # STEP 5: PROCESS FRAME BASED ON CAMERA TYPE
        # ==================================================

        # These variables will be used by the information
        # overlay later.
        #
        # We initialize them here so that both the normal
        # and thermal pipelines provide the information
        # required by the display.


        # Number of objects detected in the current frame.
        object_count = 0


        # Text describing how the frame was processed.
        enhancement_status = "NONE"


        # Text describing the current lighting condition.
        light_status = "UNKNOWN"


        # --------------------------------------------------
        # NORMAL / RGB CAMERA
        # --------------------------------------------------
        if camera_type == "normal":

            # Process the RGB frame.
            #
            # If it is bright:
            #       original frame is returned.
            #
            # If it is dark:
            #       Gamma + CLAHE is applied.

            """
            # Artificially darken the frame for testing. 
            # Pass "dark_frame" instead of "frame" into process_frame().
            
            # Slightly darker
            dark_frame = (frame * 0.50).astype("uint8")

            # Dark
            dark_frame = (frame * 0.25).astype("uint8")

            # Very dark
            dark_frame = (frame * 0.10).astype("uint8")

            # Extremely dark
            dark_frame = (frame * 0.05).astype("uint8")
            """

            dark_frame = (frame * 0.009).astype("uint8")

            # Process the original frame normally.
            processed_frame, low_light, brightness = process_frame(frame)


            # --------------------------------------------------
            # Determine lighting / enhancement status
            # --------------------------------------------------

            if low_light:

                light_status = "LOW LIGHT"
                enhancement_status = "GAMMA + CLAHE"

            else:

                light_status = "NORMAL"
                enhancement_status = "NONE"


        # --------------------------------------------------
        # THERMAL CAMERA
        # --------------------------------------------------

        elif camera_type == "thermal":

            # Thermal frames follow a different pipeline.
            #
            # We do NOT apply Gamma + CLAHE here because
            # thermal data has different characteristics
            # from normal RGB images.
            #
            # The thermal frame will eventually be passed
            # through a thermal-trained object detection model.

            processed_frame = process_thermal_frame(frame)


            # Thermal cameras do not use our normal
            # RGB brightness classification.
            light_status = "THERMAL"

            enhancement_status = "THERMAL PROCESSING"

            # Brightness is not currently calculated for thermal frames.
            brightness = 0



        # ==================================================
        # STEP 6: YOLO OBJECT DETECTION
        # ==================================================

        # Run the object detection model on the processed
        # frame.
        #
        # For normal cameras:
        #
        #     Original/Dark frame
        #          ↓
        #     Gamma + CLAHE if required
        #          ↓
        #     processed_frame
        #          ↓
        #     YOLO
        #
        # For thermal cameras:
        #
        #     Thermal preprocessing
        #          ↓
        #     processed_frame
        #          ↓
        #     YOLO
        #
        # NOTE:
        # We will later use a separate thermal-trained model
        # for thermal cameras.


        results = detect_objects(
            processed_frame
        )


        # We process one frame at a time, so the first
        # result corresponds to our current frame.
        result = results[0]


        # --------------------------------------------------
        # Draw YOLO detections
        # --------------------------------------------------

        # result.plot() creates a copy of the frame with:
        #
        #     Bounding boxes
        #     Class names
        #     Confidence scores
        #
        # drawn on top of the detected objects.

        processed_frame = result.plot()


        # --------------------------------------------------
        # Count detected objects
        # --------------------------------------------------

        # result.boxes contains the bounding boxes detected
        # in the current frame.
        #
        # Therefore its length tells us how many objects
        # YOLO detected.

        if result.boxes is not None:

            object_count = len(result.boxes)


        # ==================================================
        # STEP 7: CALCULATE FPS
        # ==================================================

        # Get the current time after the frame has gone
        # through our processing pipeline.
        current_time = time.time()


        # Calculate how much time passed since the previous
        # frame was processed.
        time_difference = current_time - previous_time


        # Avoid division by zero.
        if time_difference > 0:

            fps = 1 / time_difference

        else:
            fps = 0


        # Save current time so that it becomes the
        # previous time for the next frame.
        previous_time = current_time





        # ==================================================
        # STEP 8: DISPLAY CCTV AI INFORMATION
        # ==================================================

        # Display the camera type on the frame.
        # For: 
        # cv2.putText(frame, text, (x, y), font, font_scale, color, thickness)

        # Parameters:
        #
        #  processed_frame
        #     → Frame on which the text is drawn.
        #
        #  text
        #     → Text to display.
        #
        #  (20, 35)
        #     → Text position: (x, y) in pixels.
        #        x = 20 pixels from the left
        #        y = 35 pixels from the top
        #
        #  cv2.FONT_HERSHEY_SIMPLEX
        #     → Font used for the text.
        #
        #  0.65
        #     → Font scale / text size.
        #
        #  (255, 255, 255)
        #     → Text color in BGR format.
        #        (255,255,255) = white
        #
        #  2
        #     → Text thickness in pixels.

     
        # --------------------------------------------------
        # Camera Type
        # --------------------------------------------------
        #
        # NORMAL  = RGB/standard CCTV camera
        # THERMAL = thermal/infrared camera
        #
        # This tells us which camera pipeline is currently
        # processing the incoming frame.

        cv2.putText(
            processed_frame,
            f"CAMERA: {camera_type.upper()}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1
        )


        # --------------------------------------------------
        # Lighting / Frame Status
        # --------------------------------------------------
        #
        # NORMAL:
        #     Frame has sufficient brightness.
        #
        # LOW LIGHT - ENHANCED:
        #     Frame was detected as dark and was enhanced
        #     using Gamma Correction + CLAHE.
        #
        # THERMAL:
        #     Frame comes from a thermal camera.

        if camera_type == "normal":

            if low_light:

                display_light_status = "LOW LIGHT - ENHANCED"

            else:

                display_light_status = "NORMAL LIGHT"

        else:

            display_light_status = "THERMAL"


        cv2.putText(
            processed_frame,
            f"LIGHT: {display_light_status}",
            (20, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 255),
            1
        )


        # --------------------------------------------------
        # Brightness
        # --------------------------------------------------
        #
        # Brightness represents the average pixel intensity
        # of the RGB frame.
        #
        # Range:
        #
        #     0   = completely dark
        #     255 = maximum brightness
        #
        # Lower value → darker frame
        # Higher value → brighter frame
        #
        # This value is currently used to determine whether
        # the frame requires low-light enhancement.

        if camera_type == "normal":

            cv2.putText(
                processed_frame,
                f"BRIGHTNESS: {brightness:.1f} / 255",
                (20, 95),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1
            )


        # --------------------------------------------------
        # Image Enhancement
        # --------------------------------------------------
        #
        # NONE:
        #     Original RGB frame is used.
        #
        # GAMMA + CLAHE:
        #     Gamma Correction increases visibility in dark
        #     regions, while CLAHE improves local contrast.
        #
        # THERMAL PREPROCESSING:
        #     Thermal frame is normalized/prepared for the
        #     future thermal detection model.

        cv2.putText(
            processed_frame,
            f"ENHANCEMENT: {enhancement_status}",
            (20, 125),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1
        )


        # --------------------------------------------------
        # YOLO Object Detection
        # --------------------------------------------------
        #
        # ACTIVE:
        #     YOLO is currently analyzing every processed
        #     frame to identify objects such as:
        #
        #     person, car, truck, motorcycle, etc.
        #
        # Later we can use a separate thermal-trained YOLO
        # model for thermal frames.

        cv2.putText(
            processed_frame,
            "OBJECT DETECTION: YOLO ACTIVE",
            (20, 155),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 0),
            1
        )


        # --------------------------------------------------
        # Object Count
        # --------------------------------------------------
        #
        # Represents the total number of objects detected
        # by YOLO in the CURRENT FRAME.
        #
        # Example:
        #
        #     OBJECTS: 4
        #
        # means YOLO detected four objects in this frame.
        #
        # IMPORTANT:
        # This is NOT the number of unique people.
        #
        # Unique/persistent identities will be handled later
        # by the tracking system.

        cv2.putText(
            processed_frame,
            f"OBJECTS IN FRAME: {object_count}",
            (20, 185),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 0),
            1
        )


        # --------------------------------------------------
        # Processing FPS
        # --------------------------------------------------
        #
        # FPS = Frames Per Second.
        #
        # This represents approximately how many complete
        # frames our AI pipeline is processing every second.
        #
        # Higher FPS → faster real-time processing.
        #
        # Example:
        #
        #     FPS: 25
        #
        # means approximately 25 frames are being processed
        # every second.

        cv2.putText(
            processed_frame,
            f"PROCESSING FPS: {fps:.1f}",
            (20, 215),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1
        )


        # --------------------------------------------------
        # Object Tracking
        # --------------------------------------------------
        #
        # NOT ACTIVE:
        #     YOLO currently detects objects independently
        #     in each frame.
        #
        # Later:
        #
        #     YOLO Detection
        #          ↓
        #     BoT-SORT Tracking
        #          ↓
        #     Persistent IDs
        #
        # Example:
        #
        #     Person → ID 17
        #
        # The same person can then be followed across
        # multiple frames.

        cv2.putText(
            processed_frame,
            "TRACKING: NOT ACTIVE",
            (20, 245),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (180, 180, 180),
            1
        )


        # --------------------------------------------------
        # Threat / Suspicious Activity Analysis
        # --------------------------------------------------
        #
        # NOT ACTIVE:
        #     The system currently only detects objects.
        #
        # Future pipeline:
        #
        #     Detection
        #          ↓
        #     Tracking
        #          ↓
        #     Movement Analysis
        #          ↓
        #     Behavior Analysis
        #          ↓
        #     Suspicious Activity Detection
        #
        # This will eventually determine whether detected
        # activity should generate an alert.

        cv2.putText(
            processed_frame,
            "THREAT ANALYSIS: NOT ACTIVE",
            (20, 275),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (180, 180, 180),
            1
        )
        

        # ==================================================
        # STEP 9: Display Frame
        # ==================================================
        cv2.imshow("CCTV AI Surveillance", processed_frame)


        # ==================================================
        # Exit
        # ==================================================
        # Wait 1 ms for a keyboard event.
        #
        # cv2.waitKey(1) returns the pressed key's code.
        # "& 0xFF" keeps only the lower 8 bits of that code,
        # giving us a consistent ASCII/key value.
        #
        # If the user presses 'q', exit the video loop.


        # Wait 1 millisecond for a keyboard event
        key = cv2.waitKey(1)

        # Press Q to quit 
        # (simply click the CCTV/camera window and press Q)
        if key & 0xFF == ord("q"):
            break


    # ==================================================
    # STEP 8: Clean Up
    # ==================================================

    # Release the video source
    cap.release()

    # Close OpenCV windows
    cv2.destroyAllWindows()



# ======================================================
# Program Entry Point
# ======================================================
if __name__ == "__main__":
    main()