import os
import sys

# Bootstrap project root directory into sys.path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from inference.predictor import DogCatPredictor


def main():
    """Main CLI function for single image or interactive prediction."""
    print("=" * 50)
    print("DOG vs CAT PREDICTOR")
    print("=" * 50 + "\n")

    predictor = DogCatPredictor()

    if len(sys.argv) > 1:
        image_path = sys.argv[1]
        predictor.predict(image_path)
    else:
        print("Interactive Mode")
        print("Type 'quit' or 'exit' to stop\n")

        while True:
            path = input("Enter image path: ").strip()
            image_path = (
                path[1:-1]
                if path.startswith('"') and path.endswith('"')
                else path
            )

            if image_path.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break

            if not image_path:
                continue

            try:
                predictor.predict(image_path)
            except Exception as e:
                print(f"❌ Error: {e}\n")


if __name__ == "__main__":
    main()
