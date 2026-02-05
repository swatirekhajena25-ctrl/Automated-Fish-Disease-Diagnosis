/**
 * Fish Disease Detection System - Frontend JavaScript
 * Handles image preview, form validation, and loading states
 */

// ==================== DOM Elements ====================

const fileInput = document.getElementById('fileInput');
const imagePreview = document.getElementById('imagePreview');
const preview = document.getElementById('preview');
const uploadForm = document.getElementById('uploadForm');
const submitBtn = document.getElementById('submitBtn');
const btnText = document.getElementById('btnText');
const btnSpinner = document.getElementById('btnSpinner');

// ==================== Event Listeners ====================

// Image preview on file selection
if (fileInput) {
    fileInput.addEventListener('change', function (e) {
        const file = e.target.files[0];

        if (file) {
            // Validate file type
            const validTypes = ['image/jpeg', 'image/jpg', 'image/png'];

            if (!validTypes.includes(file.type)) {
                alert('Please select a valid image file (JPG, JPEG, or PNG)');
                fileInput.value = '';
                imagePreview.style.display = 'none';
                return;
            }

            // Validate file size (16MB max)
            const maxSize = 16 * 1024 * 1024; // 16MB in bytes
            if (file.size > maxSize) {
                alert('File size must be less than 16MB');
                fileInput.value = '';
                imagePreview.style.display = 'none';
                return;
            }

            // Show preview
            const reader = new FileReader();

            reader.onload = function (e) {
                preview.src = e.target.result;
                imagePreview.style.display = 'block';

                // Smooth fade-in animation
                imagePreview.style.opacity = '0';
                setTimeout(() => {
                    imagePreview.style.transition = 'opacity 0.5s ease';
                    imagePreview.style.opacity = '1';
                }, 10);
            };

            reader.readAsDataURL(file);
        } else {
            imagePreview.style.display = 'none';
        }
    });
}

// Form submission with loading state
if (uploadForm) {
    uploadForm.addEventListener('submit', function (e) {
        // Check if file is selected
        if (!fileInput.files || fileInput.files.length === 0) {
            e.preventDefault();
            alert('Please select an image file');
            return;
        }

        // Show loading state
        submitBtn.disabled = true;
        btnText.textContent = 'Analyzing...';
        btnSpinner.style.display = 'inline-block';

        // Form will submit normally
        // Loading state will persist until page redirects
    });
}

// ==================== Helper Functions ====================

/**
 * Format file size for display
 * @param {number} bytes - File size in bytes
 * @returns {string} Formatted file size
 */
function formatFileSize(bytes) {
    if (bytes === 0) return '0 Bytes';

    const k = 1024;
    const sizes = ['Bytes', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));

    return Math.round(bytes / Math.pow(k, i) * 100) / 100 + ' ' + sizes[i];
}

/**
 * Display file information
 * @param {File} file - Selected file object
 */
function displayFileInfo(file) {
    console.log('File selected:');
    console.log('- Name:', file.name);
    console.log('- Type:', file.type);
    console.log('- Size:', formatFileSize(file.size));
}

// Add file info logging when file is selected
if (fileInput) {
    fileInput.addEventListener('change', function (e) {
        const file = e.target.files[0];
        if (file) {
            displayFileInfo(file);
        }
    });
}

// ==================== Page Load Animations ====================

document.addEventListener('DOMContentLoaded', function () {
    // Fade in cards on page load
    const cards = document.querySelectorAll('.card');
    cards.forEach((card, index) => {
        card.style.opacity = '0';
        card.style.transform = 'translateY(20px)';

        setTimeout(() => {
            card.style.transition = 'all 0.5s ease';
            card.style.opacity = '1';
            card.style.transform = 'translateY(0)';
        }, 100 * index);
    });

    // Auto-dismiss alerts after 5 seconds
    const alerts = document.querySelectorAll('.alert');
    alerts.forEach(alert => {
        setTimeout(() => {
            const bsAlert = new bootstrap.Alert(alert);
            bsAlert.close();
        }, 5000);
    });
});

// ==================== Drag and Drop Support ====================

if (fileInput) {
    const dropArea = fileInput.closest('.card');

    // Prevent default drag behaviors
    ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
        dropArea.addEventListener(eventName, preventDefaults, false);
        document.body.addEventListener(eventName, preventDefaults, false);
    });

    // Highlight drop area when item is dragged over it
    ['dragenter', 'dragover'].forEach(eventName => {
        dropArea.addEventListener(eventName, highlight, false);
    });

    ['dragleave', 'drop'].forEach(eventName => {
        dropArea.addEventListener(eventName, unhighlight, false);
    });

    // Handle dropped files
    dropArea.addEventListener('drop', handleDrop, false);
}

function preventDefaults(e) {
    e.preventDefault();
    e.stopPropagation();
}

function highlight(e) {
    this.classList.add('border-primary');
    this.style.borderWidth = '3px';
}

function unhighlight(e) {
    this.classList.remove('border-primary');
    this.style.borderWidth = '1px';
}

function handleDrop(e) {
    const dt = e.dataTransfer;
    const files = dt.files;

    if (files.length > 0) {
        fileInput.files = files;

        // Trigger change event to show preview
        const event = new Event('change', { bubbles: true });
        fileInput.dispatchEvent(event);
    }
}

console.log('Fish Disease Detection System - JavaScript Loaded ✓');
