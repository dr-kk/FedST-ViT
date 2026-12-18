import av

path = r"D:\RnD\ST-EdgeViT\datasets\HMDB51\wave\wave\Newall_Green_High_Students_Waving_Goodbye_wave_u_cm_np1_fr_med_0.avi"

with av.open(path, metadata_errors="replace") as container:
    count = sum(1 for frame in container.decode(video=0))

assert count > 0

print("Decoded frames:", count)
print("HMDB51 METADATA FIX PASSED")
