# Minas

El modelo de **minas** busca clasificar las cuadrillas que componen la geografía nacional, de acuerdo a la composición de su cartera para poder hacer una definición estadística de la dificultad de dichas cuadrillas.

### Corrida semanal en producción

Se cosecha solo `week` con `get_dataset`, con el mismo `min_weeks` del entrenamiento. Es decir, `week` es la partición semanal y corre con `"production_mode": true` en `config/params.json`. Los demás parámetros se mantienen fijos.

La salida ya trae el layout de la tabla `ma_bdbaz.ml_cyc_clasificacion_minas`.

### Tablas consultadas respecto a modelo anterior

#### Se conservan:
- `rd_baz_bdclientes.rd_cat_tiempo`
- `rd_baz_bdclientes.rd_clasificacteu`
- `ec_baz_bdclientes.ec_cre_comportamental_layout_cerebro_full`
- `ma_bdbaz.ma_cyc_comportamiento_saldo_en_riesgo`
- `cd_baz_bdclientes.cd_cre_detalle_pedido`
- `cd_baz_bdclientes.cd_cre_historica`
- `cd_baz_bdclientes.cd_cre_originacion_unica`
- `rd_baz_bdclientes.rd_taregconvcu`

#### Se quitaron
- `cd_baz_bdclientes.cd_gen_fechas_cat`
- `cu_gs_bdsopoperlog.cu_ebx_catr_gs_historico_geo_mic`: era un catálogo fijo de cuadrillas; se sustituyó por rd_tazgcuadrilla.
- `cu_gs_bdsopoperlog.cu_ebx_catm_gs_fitires_niveles`: catálogo harcodeado de fitires, se debe sustituir por rd_gs_bdsopoperlog ~ rd_ebx_catm_gs_fitires_niveles
- `rd_baz_bdclientes.rd_tacoloresscore`
- `rd_baz_bdclientes.rd_credinvestigacion`
- `cd_baz_bdclientes.cd_gestion_cobranza_cliente`
- `rd_baz_bdclientes.rd_tadetprompagocu`
- `rd_baz_bdclientes.rd_mplsdet4`
- `cd_baz_bdclientes.cd_cte_master`

#### Se añadieron
- `rd_baz_bdclientes.rd_tazgcuadrilla`
- `ma_bdbaz.ma_cyc_predictivo_segm_cobza_cmax`
- `ec_baz_bdclientes.ec_cre_comportamental_bhs_score`
- `ws_cyc_analitica.tt_1200456_fitires_niveles_20261023` ~ rd_gs_bdsopoperlog.rd_ebx_catm_gs_fitires_niveles
- `rd_baz_bdclientes.rd_fechas_semanas`
- `ma_bdbaz.ma_cyc_comportamiento_cliente_estrategico`
- `ma_bdbaz.ml_cyc_clasificacion_minas`
- `rd_baz_bdclientes.rd_tacuadrillas`

### Ejecución

Desde el directorio raíz:

```bash
cd bin
./main.sh
```