import os
import cv2
import time
import numpy as np
from multiprocessing import Process, Pipe, cpu_count

# === Obtener rutas de imágenes ===
def obtener_rutas_imagenes(directorio):
    rutas = []
    for archivo in os.listdir(directorio):
        if archivo.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
            rutas.append(os.path.join(directorio, archivo))
    return rutas

# === Aplicar filtro simple ===
def aplicar_filtro(imagen):
    return cv2.blur(imagen, (25, 25))

# === Versión serial ===
def canal_serial(directorio_entrada, directorio_salida):
    os.makedirs(directorio_salida, exist_ok=True)
    inicio = time.time()
    rutas_imagenes = obtener_rutas_imagenes(directorio_entrada)

    for ruta in rutas_imagenes:
        imagen = cv2.imread(ruta)
        if imagen is None:
            continue
        filtrada = aplicar_filtro(imagen)
        cv2.imwrite(os.path.join(directorio_salida, os.path.basename(ruta)), filtrada)
    fin = time.time()

    print(f"[SERIAL] Tiempo total: {fin - inicio:.4f} segundos")
    return fin - inicio

# === Dividir lista en fragmentos ===
def dividir_en_fragmentos(datos, n):
    k, m = divmod(len(datos), n)
    return [datos[i*k + min(i, m):(i+1)*k + min(i+1, m)] for i in range(n)]

# === Etapa del canal (procesa sus propias imágenes) ===
def etapa_canal(rutas, directorio_entrada, directorio_salida, conexion):
    nombres_resultado = []
    for ruta in rutas:
        imagen = cv2.imread(ruta)
        if imagen is None:
            continue
        filtrada = aplicar_filtro(imagen)
        nombre = os.path.basename(ruta)
        cv2.imwrite(os.path.join(directorio_salida, nombre), filtrada)
        nombres_resultado.append(nombre)
    conexion.send(nombres_resultado)
    conexion.close()

# === Versión paralela con Pipe ===
def canal_paralelo(directorio_entrada, directorio_salida, num_procesos):
    os.makedirs(directorio_salida, exist_ok=True)
    rutas_imagenes = obtener_rutas_imagenes(directorio_entrada)
    fragmentos = dividir_en_fragmentos(rutas_imagenes, num_procesos)

    procesos = []
    conexiones_padre = []

    inicio = time.time()
    for fragmento in fragmentos:
        conexion_padre, conexion_hijo = Pipe()
        p = Process(target=etapa_canal, args=(fragmento, directorio_entrada, directorio_salida, conexion_hijo))
        procesos.append(p)
        conexiones_padre.append(conexion_padre)
        p.start()
    
    resultados = []
    for conexion in conexiones_padre:
        resultados.extend(conexion.recv())

    for p in procesos:
        p.join()

    fin = time.time()
    print(f"[PARALELO] Tiempo total con {num_procesos} procesos: {fin - inicio:.4f} segundos")
    return fin - inicio

# === MAIN ===
if __name__ == "__main__":
    directorio_entrada = "imagenes"
    salida_serial = "salida_serial"
    salida_paralela = "salida_paralela"

    print(f"Número de núcleos recomendados: {cpu_count()}")
    num_procesos = int(input("Ingrese el número de procesos a usar: "))

    print("\n=== Procesamiento SERIAL ===")
    tiempo_serial = canal_serial(directorio_entrada, salida_serial)

    print("\n=== Procesamiento PARALELO ===")
    tiempo_paralelo = canal_paralelo(directorio_entrada, salida_paralela, num_procesos)

    aceleracion = tiempo_serial / tiempo_paralelo if tiempo_paralelo > 0 else 0
    print(f"\n[ACELERACIÓN] Speedup: {aceleracion:.2f}x\n")
