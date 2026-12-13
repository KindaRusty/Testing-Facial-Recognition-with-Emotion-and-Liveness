#include <Arduino_LED_Matrix.h>
#include <Arduino_RouterBridge.h>

#include "heart_frames.h"

Arduino_LED_Matrix matrix;
volatile bool recognized = false;

// Called from Python. Only sets a flag, so the call returns at once.
void person_recognized() {
  recognized = true;
}

void setup() {
  matrix.begin();
  matrix.clear();
  matrix.loadFrame(HeartStatic);

  Bridge.begin();
  Bridge.provide("person_recognized", person_recognized);
}

void loop() {
  if (recognized) {
    recognized = false;
    matrix.loadSequence(HeartAnim);
    matrix.playSequence();
    delay(1000);
    matrix.loadFrame(HeartStatic);
  }
  delay(10);
}
