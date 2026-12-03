# 🐾 Wearable Pet Monitoring System with Edge–Cloud AI
![Project Status](https://img.shields.io/badge/Status-Developed-brightgreen)
![Hardware](https://img.shields.io/badge/Hardware-ESP32%20%7C%20MPU6500%20%7C%20MAX3010%20%7C%202DS18B20%20%7C%20INMP441-blue)
![AI](https://img.shields.io/badge/AI-TinyML%20%7C%201D--CNN%20%7C%20Multimodal:CRNN-orange)


**Design and Development of a Real-Time Wearable Pet Monitoring System with AI Enhancement**

An ESP32-based wearable monitoring prototype designed to analyse canine physical activity, physiological signals and vocalisations through a combination of **Edge AI, Cloud AI and IoT technologies**.

The system combines an INT8-quantised 1D-CNN running locally on the ESP32 for immediate physical anomaly detection with a cloud-based Multi-Scale CRNN for acoustic emotion classification. The resulting analysis is delivered through a native Android application.

**Author:** Tang Jia Jian  
**Institution:** Universiti Tunku Abdul Rahman (UTAR), Kampar  
**Project:** Final Year Project (2026)

---

## 🏗️ 1. System Architecture

<img width="940" height="446" alt="image" src="https://github.com/user-attachments/assets/31050df2-b0c1-4cf1-9372-0ef8de6177ef" />

<!-- IMAGE PLACEHOLDER 1: Insert Figure 3.1 – Top-down System Architecture from the FYP2 report -->

### Architecture Overview

The system consists of four main layers:

**1. Perception Layer – Sensor Acquisition**

- MAX30102: Physiological monitoring using PPG signals.
- MPU6500: Motion and activity sensing using accelerometer and gyroscope data.
- DS18B20: Temperature monitoring.
- INMP441: Digital microphone for canine vocalisation recording.

**2. Edge Layer – ESP32 and TinyML**

- ESP32 dual-core architecture using FreeRTOS.
- Core 1 handles continuous sensor acquisition and local TinyML inference.
- INT8-quantised 1D-CNN processes physiological and motion-related time-series data.
- Local LED and buzzer actuation provides immediate alerts without waiting for cloud responses.

**3. Cloud Layer – FastAPI and CRNN**

- Python FastAPI backend deployed on Render.
- Multi-Scale CRNN processes acoustic features extracted from Log-Mel spectrograms.
- Heuristic fallback handles silent or unsuitable audio input.
- Multimodal late fusion combines acoustic and physiological risk information.

**4. Presentation Layer – Android Application**

- Native Android application developed using Kotlin.
- Displays live monitoring information and AI-generated emotional classifications.
- Provides dashboard visualisation, sensor graphs and historical alert records.

---

## 🔬 2. Hardware Prototype

<img width="940" height="705" alt="image" src="https://github.com/user-attachments/assets/ccff72bd-d932-4c99-85de-ee229c026dd8" />

<!-- IMAGE PLACEHOLDER 2: Insert Figure 5.1 – Full Breadboard Assembly from the FYP2 report -->

The physical prototype integrates the ESP32 microcontroller with multiple sensing and output components.

### Verified Hardware Pinout

| Component | Interface | ESP32 Connection |
|---|---|---|
| MAX30102 | I2C | SDA GPIO 21, SCL GPIO 22 |
| MPU6500 | I2C | SDA GPIO 21, SCL GPIO 22 |
| SSD1306 OLED | I2C | SDA GPIO 21, SCL GPIO 22 |
| INMP441 | I2S | SCK GPIO 18, WS GPIO 19, SD GPIO 23 |
| DS18B20 | 1-Wire | GPIO 15 |
| Red LED and Active Buzzer | GPIO output | Refer to firmware definitions |

The I2C devices share a common communication bus, while the microphone uses I2S for digital audio acquisition.

---

## ⚙️ 3. Technical Implementation

### 3.1 Embedded Firmware and Edge AI

The embedded firmware was developed using C++ and Arduino IDE.

Key implementation features include:

- FreeRTOS dual-core task allocation to separate real-time sensor acquisition from network communication.
- Continuous sensor polling at 20 ms intervals.
- INT8 model quantisation using TensorFlow Lite for Microcontrollers (TFLM).
- Static tensor arena allocation of 60 KB to accommodate the quantised TinyML model.
- FreeRTOS mutex-based snapshot management to coordinate sensor data between processing tasks.
- Local temperature threshold monitoring and motion anomaly detection.

The local safety mechanism allows the ESP32 to activate its LED and buzzer independently of cloud availability.

### 3.2 Cloud AI and Multimodal Processing

The cloud backend was developed using Python and FastAPI and deployed on Render.

The acoustic processing pipeline consists of:

1. Receive sensor information and audio through HTTPS multipart/form-data POST requests.
2. Extract the uploaded audio waveform.
3. Generate 128-bin Log-Mel spectrogram features using Librosa.
4. Perform acoustic classification using a Multi-Scale CRNN.
5. Apply heuristic fallback logic when audio is silent or unsuitable for inference.
6. Combine acoustic and physiological risk through a multimodal late-fusion strategy.
7. Return structured JSON results to the ESP32 and connected application.

The system captures 0.5-second audio segments at 16 kHz, corresponding to 8,000 samples.

### 3.3 Android Application

The mobile client was developed using Android Studio and Kotlin.

Main application components:

- **MainActivity:** Main monitoring interface and live emotional status.
- **DashboardActivity:** Visualisation of physiological measurements using graphs.
- **HistoryActivity:** Historical alert and monitoring records.

The application communicates with the FastAPI backend through REST APIs and displays the processed monitoring results.

---

## 📊 4. Model Evaluation and System Performance

### 4.1 Edge AI – 1D-CNN Motion Classification

| Evaluation Metric | Measured Result |
|---|---:|
| Validation Accuracy | 64.31% |
| Validation Loss | 0.6460 |
| Quantised Model Size | ~24.8 KB |
| Tensor Arena Allocation | 60 KB |
| Local Inference Latency | <100 ms |

The quantised 1D-CNN was evaluated using motion data derived from the Dog Behaviour Analysis Dataset. The model classifies normal resting/locomotion and abnormal or erratic movement.

### 4.2 Cloud AI – Multi-Scale CRNN

The cloud acoustic model was evaluated using 12,376 preprocessed Log-Mel spectrogram samples, with 2,476 samples reserved for testing.

| Classification Class | Precision | Recall | F1-Score | Test Samples |
|---|---:|---:|---:|---:|
| Happy / Playful | 0.13 | 0.03 | 0.05 | 201 |
| Anxious / Stress | 0.92 | 0.98 | 0.95 | 2,275 |
| Overall Accuracy | - | - | **90.51%** | **2,476** |

**Evaluation consideration:** The dataset contains substantial class imbalance. Although the overall accuracy reached 90.51%, the Happy class achieved only 0.03 recall. This limitation motivated the integration of physiological information through multimodal late fusion.

<img width="759" height="287" alt="image" src="https://github.com/user-attachments/assets/c8ff4ba3-7a3e-4bcc-a688-9a50e31ba20d" />

<img width="553" height="216" alt="image" src="https://github.com/user-attachments/assets/bf427f49-52e2-4f1b-adc7-998c3b9f68ba" />

<img width="726" height="560" alt="image" src="https://github.com/user-attachments/assets/af4352bb-c6f5-4fb6-be01-a47bef5b27f9" />

<!-- IMAGE PLACEHOLDER 3: Insert Figure 6.3 – Cloud Audio CRNN Evaluation Metrics (Accuracy/Loss, Classification Report and Confusion Matrix) -->

### 4.3 Multimodal Late Fusion

The system combines acoustic classification with physiological measurements to improve distress-alert reliability.

During the reported 15-case physical evaluation, the late-fusion mechanism corrected 12 cases in which the acoustic model incorrectly classified happy vocalisations as anxious.

The report recorded a reduction in the distress-alert false-positive rate:

**18.3% → 4.7%**

This demonstrates the potential benefit of using physiological information to complement audio-based classification.

### 4.4 End-to-End System Latency

| Processing Stage | Measured Time |
|---|---:|
| Sensor Polling | 20 ms |
| Local TinyML Inference | <100 ms |
| Audio Capture | 500 ms |
| HTTPS Network Round Trip | ~2–3 s |
| Cloud CRNN and Late Fusion | ~4 s |
| Total End-to-End Cycle | ~7.1–8.2 s |

<img width="940" height="583" alt="image" src="https://github.com/user-attachments/assets/a9fa2a7a-3e8c-4693-b8af-7cefe9f03c7c" />

<!-- IMAGE PLACEHOLDER 4: Insert Figure 6.4 – Arduino IDE Serial Monitor showing successful HTTP 200 transmission and latency measurement -->

Local safety actuation remains independent of the cloud processing cycle, allowing immediate hardware alerts even when network communication is delayed.

---

## 📱 5. Android Application Interface

<img width="940" height="519" alt="image" src="https://github.com/user-attachments/assets/dd76a60e-5992-4cc4-b2fe-e8cb497038ec" />

<!-- IMAGE PLACEHOLDER 5: Insert Figure 5.18 – Android MainActivity, DashboardActivity and HistoryActivity screenshots -->

The Android application provides a visual interface for monitoring the system's output.

Main features include:

- Live emotional classification.
- Heart-rate and temperature monitoring.
- Physiological trend visualisation.
- Historical alert records.
- Communication with the FastAPI backend through REST APIs.

---

## 📂 6. Repository Structure

```text
Dog-Monitoring-FYP/
│
├── Android_App/
│   └── Native Android application (Kotlin)
│
├── ESP32_Code/
│   └── ESP32 embedded firmware
│
├── Model_Training/
│   └── AI model training and preprocessing notebooks
│
├── Datasets/
│   └── Dataset documentation and references
│
├── Cloud_Audio_CRNN_Advance.h5
├── Cloud_Audio_CRNN_Model.h5
│
├── main.py
├── requirements.txt
├── Procfile
│
└── README.md
```

---

## 🛠️ 7. Installation and Deployment

### 7.1 Cloud Backend

Clone the repository:

```bash
git clone https://github.com/Sci-arch/Dog-Monitoring-FYP.git

cd Dog-Monitoring-FYP
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the FastAPI server locally:

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

The interactive API documentation is available at:

```text
http://localhost:8000/docs
```

For cloud deployment, configure the Render service using the included `Procfile` and ensure the required model files are available.

### 7.2 ESP32 Firmware

1. Open the firmware sketch inside `/ESP32_Code` using Arduino IDE.
2. Configure the ESP32 board and required libraries.
3. Update the Wi-Fi configuration and FastAPI endpoint using local credentials.
4. Connect the hardware components according to the verified pinout.
5. Compile and upload the firmware to the ESP32.

### 7.3 Android Application

1. Open `/Android_App` using Android Studio.
2. Configure the backend API base URL.
3. Build and install the application on an Android device.
4. Connect the application to the deployed FastAPI backend.

---

## 🧪 8. Project Limitations and Future Improvements

The project demonstrates a working Edge–Cloud prototype, but several limitations remain:

- The acoustic training dataset has significant class imbalance, particularly for the Happy / Playful classification.
- Cloud-based emotional analysis depends on network availability and server processing time.
- ESP32 SRAM constraints limit the complexity of locally deployed AI models.
- The current physical prototype uses a breadboard assembly and USB power during testing.
- Further sensor calibration and real-world canine data collection are required to improve model generalisation.

Future improvements include PCB integration, a compact rechargeable battery-powered enclosure, improved dataset balance and expanded real-world testing.

**Note:** This project is an academic monitoring prototype and is not intended to replace professional veterinary diagnosis.

---

## 👨‍💻 Author

**Tang Jia Jian**

Bachelor of Computer Science (Honours)  
Universiti Tunku Abdul Rahman (UTAR), Kampar

GitHub: [Sci-arch](https://github.com/Sci-arch)

Project Year: 2026
