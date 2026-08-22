import cv2


def get_video_source():
    """
    Ask the user which type of camera/video source
    they want to use.

    Returns:
        A dictionary containing:
        - source: The actual video source
        - type: The type of camera/input

        Returns None if the user chooses to exit
        or enters an invalid option.
    """

    print("\n========================================")
    print("       CCTV AI SURVEILLANCE SYSTEM")
    print("========================================")

    print("\nSelect video source:")
    print("1. Saved video")
    print("2. Webcam")
    print("3. RTSP CCTV stream")
    print("4. Thermal camera")
    print("5. Exit")

    # Ask the user to select a source.
    choice = input("\nEnter choice: ").strip()


    # --------------------------------------------------
    # 1. Saved Video
    # --------------------------------------------------

    if choice == "1":

        # Example:
        # ../videos/test.mp4
        path = input("Enter video path: ").strip()

        return {
            "source": path,

            # "normal" means this is a normal
            # visible-light/RGB video.
            "type": "normal"
        }


    # --------------------------------------------------
    # 2. Webcam
    # --------------------------------------------------

    elif choice == "2":

        return {
            # 0 tells OpenCV to use the default webcam.
            # with "cv2.VideoCapture(0)"   
            # 0th camera, in case of multiple camera
            "source": 0,

            # Normal RGB/visible-light camera.
            "type": "normal"
        }


    # --------------------------------------------------
    # 3. RTSP CCTV Stream
    # --------------------------------------------------

    elif choice == "3":

        # Example:
        # rtsp://username:password@192.168.1.100:554/stream
        rtsp_url = input("Enter RTSP URL: ").strip()

        return {
            "source": rtsp_url,

            # Most normal CCTV cameras provide
            # a visible-light/RGB stream.
            "type": "normal"
        }


    # --------------------------------------------------
    # 4. Thermal Camera
    # --------------------------------------------------

    elif choice == "4":

        # A thermal camera could be connected through:
        #
        # - USB
        # - Camera index
        # - RTSP
        # - Manufacturer-specific stream
        #
        # For now, we simply ask for the source.
        thermal_source = input(
            "Enter thermal camera source: "
        ).strip()

        return {
            "source": thermal_source,

            # This tells the rest of our application
            # that the incoming frames are thermal.
            "type": "thermal"
        }


    # --------------------------------------------------
    # 5. Exit
    # --------------------------------------------------

    elif choice == "5":

        return None


    # --------------------------------------------------
    # Invalid Choice
    # --------------------------------------------------

    else:

        print("\nInvalid choice.")
        return None