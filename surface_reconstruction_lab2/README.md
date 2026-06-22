# Лабораторная работа 2: восстановление полигональной поверхности из облака точек

Задача: по облаку точек получить набор полигонов, задающих исходный объект.  
Используется тот же датасет `19.zip` с OBJ-моделями.

В исходном архиве объекты уже заданы как `.obj`-сетки. Поэтому pipeline устроен так:

1. исходная OBJ-сетка читается из `data/raw/19.zip`;
2. с поверхности сетки равномерно сэмплируется облако точек;
3. по облаку точек восстанавливается полигональный меш;
4. результат сохраняется в `.obj`;
5. качество сравнивается с исходной сеткой по Chamfer distance, Hausdorff distance, площади и числу полигонов.

По умолчанию общий файл `19.obj` не используется, потому что он содержит всю сцену целиком. В обработку идут отдельные объекты `19.01.obj` ... `19.08.obj`.

## Реализованные методы

### 1. Convex Hull
Базовый устойчивый метод: строит выпуклую оболочку облака точек. Быстро работает, но плохо восстанавливает вогнутости и отверстия.

### 2. Alpha Shape 3D
Метод на основе 3D Delaunay triangulation. Из тетраэдров оставляются только те, у которых радиус описанной сферы меньше адаптивного порога. Граничные треугольники образуют восстановленную поверхность.

### 3. Voxel Surface
Облако точек помещается в регулярную 3D-сетку. Для занятых вокселей строятся квадратные грани на границе с пустым пространством. Метод грубее, но устойчив и явно формирует полигональную поверхность.

## Структура проекта

```text
surface_reconstruction_lab2/
├── configs/
│   └── default.yaml
├── data/
│   └── raw/
│       └── 19.zip
├── docs/
│   └── lab_report.md
├── outputs/
│   ├── figures/
│   ├── metrics/
│   ├── point_clouds/
│   └── reconstructed_meshes/
├── src/
│   └── surface_reconstruction_lab/
│       ├── cli.py
│       ├── io.py
│       ├── metrics.py
│       ├── pipeline.py
│       ├── point_cloud.py
│       ├── reconstruction.py
│       └── visualization.py
├── tests/
├── Dockerfile
├── Makefile
├── pyproject.toml
└── requirements.txt
```

## Быстрый запуск

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=src python -m surface_reconstruction_lab.cli --config configs/default.yaml
```

Или через Makefile:

```bash
make install
make run
```

Тесты:

```bash
make test
```

## Результаты текущего запуска

| Метод | Mean Chamfer distance | Mean Hausdorff distance | Mean area ratio | Mean faces | Mean runtime, sec |
|---|---:|---:|---:|---:|---:|
| Alpha Shape 3D | 0.002219 | 0.108678 | 0.669308 | 1112.25 | 0.194636 |
| Voxel Surface | 0.002745 | 0.098605 | 1.353680 | 2797.75 | 0.014213 |
| Convex Hull | 0.004500 | 0.161782 | 0.861901 | 157.75 | 0.002165 |

По Chamfer distance лучший метод в этом запуске — **Alpha Shape 3D**. Convex Hull самый быстрый, но даёт худшую геометрию на вогнутых участках. Voxel Surface даёт много полигонов и неплохой Hausdorff distance, но завышает площадь поверхности из-за ступенчатой воксельной формы.

## Где лежат результаты

- `outputs/point_clouds/*.xyz` — сгенерированные облака точек;
- `outputs/reconstructed_meshes/convex_hull/*.obj` — реконструкция Convex Hull;
- `outputs/reconstructed_meshes/alpha_shape/*.obj` — реконструкция Alpha Shape;
- `outputs/reconstructed_meshes/voxel_surface/*.obj` — реконструкция Voxel Surface;
- `outputs/metrics/reconstruction_metrics.csv` — метрики по каждому объекту и методу;
- `outputs/metrics/summary.csv` — агрегированное сравнение методов;
- `outputs/figures/chamfer_by_method.png` — график качества;
- `outputs/figures/faces_vs_error.png` — зависимость ошибки от числа полигонов.
