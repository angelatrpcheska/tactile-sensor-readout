"""Read sensor identity without requiring new keys in historical trial archives."""


def selected_sensor(archive):
    if 'selected_sensor' not in archive:
        return None  # Historical data did not assign a physical sensor identity.
    value = str(archive['selected_sensor'].item())
    if value not in ('LEFT', 'RIGHT', 'SINGLE'):
        raise ValueError(f'Unexpected selected_sensor metadata: {value}')
    return value


def trial_label(name, archive):
    sensor = selected_sensor(archive)
    return f'{name}_{sensor}' if sensor in ('LEFT', 'RIGHT') else name


def sensor_caption(trial_names):
    sensors = sorted({sensor for name in trial_names for sensor in ('LEFT', 'RIGHT')
                      if name.endswith('_' + sensor)})
    return 'Selected sensor: ' + ', '.join(sensors) if sensors else ''
