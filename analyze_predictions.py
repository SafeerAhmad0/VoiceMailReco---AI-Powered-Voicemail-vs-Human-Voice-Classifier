import re

def analyze_predictions(file_path):
    # Initialize counters
    total_files = 0
    correct_predictions = 0
    incorrect_predictions = 0
    confidence_scores = []
    
    # Open and read the file
    with open(file_path, 'r', encoding='utf-8') as file:
        # Skip the header line
        next(file)
        next(file)  # Skip the separator line
        
        for line in file:
            line = line.strip()
            if not line:
                continue
                
            # Parse the line using regex
            match = re.match(r'^(.+?)\s*\|\s*(\w+)\s+(\d+\.\d+)%\s*\|\s*(✓|✗)', line)
            if not match:
                continue
                
            filename = match.group(1).strip()
            prediction = match.group(2).strip()
            confidence = float(match.group(3))
            is_correct = match.group(4) == '✓'
            
            # Determine expected label from filename
            expected_label = 'Human' if filename.lower().startswith('human') else 'Voicemail'
            
            # Update counters
            total_files += 1
            if is_correct:
                correct_predictions += 1
            else:
                incorrect_predictions += 1
            
            confidence_scores.append(confidence)
    
    # Calculate statistics
    accuracy = (correct_predictions / total_files) * 100 if total_files > 0 else 0
    avg_confidence = sum(confidence_scores) / len(confidence_scores) if confidence_scores else 0
    min_confidence = min(confidence_scores) if confidence_scores else 0
    max_confidence = max(confidence_scores) if confidence_scores else 0
    
    # Print summary
    print("\n=== Prediction Analysis Report ===")
    print(f"Total files analyzed: {total_files}")
    print(f"Correct predictions: {correct_predictions}")
    print(f"Incorrect predictions: {incorrect_predictions}")
    print(f"\nAccuracy: {accuracy:.2f}%")
    print(f"Average confidence: {avg_confidence:.2f}%")
    print(f"Minimum confidence: {min_confidence:.2f}%")
    print(f"Maximum confidence: {max_confidence:.2f}%")
    
    # Calculate class-wise accuracy if needed
    # (This would require knowing the ground truth for each file)

if __name__ == "__main__":
    # Replace with your actual file path
    prediction_file = "prediction_results2.txt"
    analyze_predictions(prediction_file)
