# Minas

El modelo de **minas** busca clasificar las cuadrillas que componen la geografía nacional, de acuerdo a la composición de su cartera para poder hacer una definición estadística de la dificultad de dichas cuadrillas.

### Corrida semanal en producción

Se cosecha solo `week` con `get_dataset`, con el mismo `min_weeks` del entrenamiento. Es decir, `week` es la partición semanal y corre con `"production_mode": true` en `config/params.json`. Los demás parámetros se mantienen fijos.

La salida ya trae el layout de la tabla `ma_bdbaz.ml_cyc_clasificacion_minas`.

### Ejecución

Desde el directorio raíz:

```bash
cd bin
./main.sh
```