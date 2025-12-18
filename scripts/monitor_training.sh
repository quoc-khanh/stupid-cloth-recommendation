#!/bin/bash
# Monitor training progress

LOG_FILE="/home/tran-dam-quoc-khanh/Documents/CV/training_early_stopping.log"

echo "=========================================="
echo "Training Progress Monitor"
echo "=========================================="
echo ""

# Check if log file exists
if [ ! -f "$LOG_FILE" ]; then
    echo "Log file not found: $LOG_FILE"
    exit 1
fi

# Show completed epochs
echo "Completed Epochs:"
grep "Epoch [0-9]" "$LOG_FILE" | tail -10
echo ""

# Show best metrics
echo "Best Accuracy:"
grep "New best accuracy" "$LOG_FILE" | tail -1
echo ""

# Check for early stopping
if grep -q "Early stopping triggered" "$LOG_FILE"; then
    echo "Status: Early stopping triggered ✓"
    grep "Early stopping triggered" "$LOG_FILE"
else
    echo "Status: Training in progress..."
fi

echo ""
echo "Latest metrics:"
tail -20 "$LOG_FILE"
