import numpy as np
from tensorflow.keras.models import load_model
from music21 import stream, note, chord

print("Loading model...")

model = load_model("music_model.h5")

notes_range = [
    "C4", "D4", "E4", "F4",
    "G4", "A4", "B4", "C5"
]

input_sequence = np.random.rand(
    1, 50, 1
)

prediction_output = []

print("Generating music...")

for _ in range(50):

    prediction = model.predict(
        input_sequence,
        verbose=0
    )

    index = np.argmax(
        prediction
    )

    result = notes_range[
        index %
        len(notes_range)
    ]

    prediction_output.append(
        result
    )

    input_sequence = np.roll(
        input_sequence,
        -1,
        axis=1
    )

generated_notes = []

for pattern in prediction_output:

    if "." in pattern or pattern.isdigit():

        notes_in_chord = (
            pattern.split(".")
        )

        notes_list = []

        for current_note in notes_in_chord:

            new_note = note.Note(
                int(current_note)
            )

            new_note.storedInstrument = (
                note.Piano()
            )

            notes_list.append(
                new_note
            )

        new_chord = chord.Chord(
            notes_list
        )

        generated_notes.append(
            new_chord
        )

    else:

        new_note = note.Note(
            pattern
        )

        new_note.offset = 0

        generated_notes.append(
            new_note
        )

midi_stream = stream.Stream(
    generated_notes
)

midi_stream.write(
    "midi",
    fp="generated_music.mid"
)

print(
    "Music generated successfully!"
)