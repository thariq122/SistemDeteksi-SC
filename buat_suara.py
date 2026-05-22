from gtts import gTTS

print("🔊 Sedang memperbarui file audio peringatan...")

suara_melengos = gTTS(text="Peringatan, anda sedang menengok. Tolong fokus berkendara!", lang="id")
suara_melengos.save("melengos.mp3")

suara_menunduk = gTTS(text="Bahaya! Anda sedang menunduk! Lihat jalan depan!", lang="id")
suara_menunduk.save("menunduk.mp3")

# TAMBAHAN SUARA BARU
suara_mengantuk = gTTS(text="Bahaya! Anda mengantuk! Tolong bangun dan tetap fokus!", lang="id")
suara_mengantuk.save("mengantuk.mp3")

print("💾 Sukses! Semua file mp3 peringatan berhasil diperbarui!")