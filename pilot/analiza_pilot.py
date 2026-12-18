import pandas as pd
import matplotlib.pyplot as plt

# 1. Citim datele brute de privire si fisierele de sumar
mara = pd.read_csv("MECO_Mara_gaze.csv")
rares = pd.read_csv("MECO_Rares_gaze.csv")
summary = pd.read_csv("summary.csv")
blinks = pd.read_csv("blink_events.csv")

# 2. Afisam cateva statistici de baza in consola
print("=== SUMAR PILOT ===")
print(summary[["Participant", "Recording duration (s)", "Gaze samples",
               "Device blink events", "Mean blink duration (ms)",
               "Correct answers", "Total questions"]])

print("\n=== STATISTICI COORDONATE (px) ===")
for name, df in [("Mara", mara), ("Rares", rares)]:
    print(f"\n{name}: {len(df)} esantioane")
    print(df[["gaze_x_px", "gaze_y_px"]].describe().round(1))

# 3. Harta de densitate a privirii (Gaze Density) pentru fiecare participant
for name, df in [("Mara", mara), ("Rares", rares)]:
    plt.figure(figsize=(6, 4))
    plt.hist2d(df["gaze_x_px"], df["gaze_y_px"], bins=50, cmap="hot")
    plt.gca().invert_yaxis()  # originea e sus-stanga pe ecran/camera
    plt.colorbar(label="Numar de esantioane")
    plt.title(f"{name} - Gaze Density")
    plt.xlabel("Pozitie orizontala X (px)")
    plt.ylabel("Pozitie verticala Y (px)")
    plt.tight_layout()
    plt.savefig(f"{name}_gaze_density.png", dpi=150)
    plt.close()

# 4. Evolutia privirii in timp (orizontal si vertical)
for name, df in [("Mara", mara), ("Rares", rares)]:
    # Orizontal (X)
    plt.figure(figsize=(7, 3.5))
    plt.plot(df["elapsed_s"], df["gaze_x_px"], linewidth=0.6)
    plt.title(f"{name} - Horizontal Gaze over Time")
    plt.xlabel("Timp (s)")
    plt.ylabel("X (px)")
    plt.tight_layout()
    plt.savefig(f"{name}_horizontal_gaze.png", dpi=150)
    plt.close()

    # Vertical (Y)
    plt.figure(figsize=(7, 3.5))
    plt.plot(df["elapsed_s"], df["gaze_y_px"], linewidth=0.6)
    plt.gca().invert_yaxis()
    plt.title(f"{name} - Vertical Gaze over Time")
    plt.xlabel("Timp (s)")
    plt.ylabel("Y (px)")
    plt.tight_layout()
    plt.savefig(f"{name}_vertical_gaze.png", dpi=150)
    plt.close()

# 5. Comparatia numarului de clipiri
plt.figure(figsize=(5, 3.5))
plt.bar(summary["Participant"], summary["Device blink events"], color=["#4c72b0", "#dd8452"])
plt.title("Pilot recordings | Blink event counts")
plt.ylabel("Device-detected blink events")
plt.tight_layout()
plt.savefig("blink_comparison.png", dpi=150)
plt.close()

print("\nGata! Toate graficele au fost salvate.")