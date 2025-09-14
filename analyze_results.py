import re
from collections import defaultdict

def analyze_predictions(file_path):
    # Initialize counters
    total = 0
    correct = 0
    confidence_sum = 0
    min_confidence = 100
    max_confidence = 0
    confidence_list = []
    
    # Count predictions by type
    prediction_counts = defaultdict(int)
    correct_by_type = defaultdict(int)
    
    with open(file_path, 'r', encoding='utf-8') as f:
        # Skip header lines
        next(f)  # Filename | Prediction | Confidence | Correct
        next(f)  # Separator line
        
        for line in f:
            line = line.strip()
            if not line:
                continue
                
            # Parse the line
            parts = line.split('|')
            if len(parts) < 4:
                continue
                
            filename = parts[0].strip()
            prediction = parts[1].strip()
            confidence = float(parts[2].strip().replace('%', ''))
            is_correct = parts[3].strip() == '✓'
            
            # Update counters
            total += 1
            confidence_sum += confidence
            confidence_list.append(confidence)
            min_confidence = min(min_confidence, confidence)
            max_confidence = max(max_confidence, confidence)
            
            # Track prediction types
            prediction_type = 'Human' if filename.lower().startswith('human') else 'Voicemail'
            prediction_counts[prediction_type] += 1
            
            if is_correct:
                correct += 1
                correct_by_type[prediction_type] += 1
    
    # Calculate metrics
    accuracy = (correct / total) * 100 if total > 0 else 0
    avg_confidence = confidence_sum / total if total > 0 else 0
    
    # Print results
    print(f"Total predictions: {total}")
    print(f"Correct predictions: {correct} ({accuracy:.2f}%)")
    print(f"Average confidence: {avg_confidence:.2f}%")
    print(f"Min confidence: {min_confidence:.2f}%")
    print(f"Max confidence: {max_confidence:.2f}%")
    print("\nPrediction distribution:")
    for pred_type, count in prediction_counts.items():
        correct_count = correct_by_type.get(pred_type, 0)
        accuracy = (correct_count / count) * 100 if count > 0 else 0
        print(f"  {pred_type}: {count} predictions, {accuracy:.2f}% accuracy")

if __name__ == "__main__":
    file_path = "prediction_results2.txt"
    analyze_predictions(file_path)
