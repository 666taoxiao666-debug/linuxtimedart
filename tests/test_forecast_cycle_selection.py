import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import run_forecast_cycle_selection as cycle


class SelectionTest(unittest.TestCase):
    def decisions(self, observed, direction=None, targets=None):
        n = len(observed)
        forecasts = np.array([[[0.0, 4.0]], [[1.0, 0.0]]]).repeat(n, axis=1)
        return cycle.choose(
            np.asarray(observed, float),
            np.zeros((n, 1)) if direction is None else direction,
            np.array([20.0]),
            np.array([0.0]),
            forecasts,
            np.ones((n, 4), bool) if targets is None else targets,
        )

    def test_station_can_reverse_local_choice_and_coverage_wins(self):
        target = np.array([[True, True, False, True]])
        d = self.decisions([[0.0, 0.0]], targets=target)
        np.testing.assert_array_equal(d['farm_old'], [[False] * 4])
        np.testing.assert_array_equal(d['station_old'], target)
        self.assertEqual(d['fallback'][0, 2], 'target_unavailable')

    def test_station_and_farm_fallbacks_and_tie(self):
        d = self.decisions([[1.0, np.nan], [np.nan, 0.0], [0.5, 2.0]])
        self.assertTrue(d['station_old'][0].all())
        self.assertFalse(d['station_old'][1:].any())
        self.assertEqual(
            list(d['fallback'][:, 0]), ['no_upwind_station', 'farm_history_unavailable', 'none']
        )

    def test_intersection_of_station_observations_and_both_cycles(self):
        forecast = np.array([[[0.0, 0.0, np.nan]], [[1.0, np.nan, 0.0]]])
        d = cycle.choose(
            np.zeros((1, 3)),
            np.zeros((1, 2)),
            np.array([21.0, 30.0]),
            np.zeros(2),
            forecast,
            np.ones((1, 4), bool),
        )
        self.assertEqual(d['valid_stations'][0], 0)
        self.assertFalse(d['station_old'].any())

    def test_direction_from_nearest_station_and_circular_fallback(self):
        d = np.array([[0.0, 180.0, 180.0], [np.nan, 359.0, 1.0], [np.nan] * 3])
        got = cycle.upwind(d, np.array([10.0, 20.0, 30.0]), np.array([0.0, 30.0, 180.0]))
        np.testing.assert_array_equal(got, [[False, True, False], [False, True, False], [False] * 3])

    def test_old_cycle_horizon_and_development_cutoff(self):
        hours = np.array(['2023-01-01T21', '2023-12-31T18'], dtype='datetime64[h]')
        speeds = np.repeat(np.arange(3.0, 19.0, 3.0)[:, None], 2, axis=1)
        data = {k: speeds for k in ('2023010112', '2023010106', '2023123112', '2023123106')}
        cycles, delta, supported = cycle.cached_forecasts(hours, [data], 2)
        self.assertEqual(str(cycles[1, 0]), '2023-01-01T06')
        np.testing.assert_array_equal(delta[:, 0], np.ones((2, 2)))
        np.testing.assert_array_equal(supported, [[True, True, True, False], [False] * 4])
        self.assertTrue(np.isnan(delta[:, 1]).all())

    def test_scoring_preserves_turbine_weights_and_fallback(self):
        h = np.array(['2023-01-01T10', '2023-01-05T12'], dtype='datetime64[h]')
        targets = np.array([[True] * 4, [False] * 4])
        d = dict(issue=h, **self.decisions([[0.0, 0.0]] * 2, targets=targets))
        issue = h[[1, 0, 0]].astype('datetime64[ns]').astype(np.int64)
        result = cycle.score(np.zeros((3, 4)), np.full((3, 4), 3.0), np.zeros((3, 4)), issue, d)
        self.assertEqual(result['mae_kw'], dict(latest=3.0, farm=3.0, station=1.0, half=2.0))
        self.assertEqual(result['common_target_cells'], 8)
        self.assertEqual(result['common_target_mae_kw']['station'], 0.0)
        self.assertEqual(result['station_old_fraction_origin_horizon'], 0.5)

    def test_empty_resample_is_reported(self):
        h = np.array(['2023-01-01T10', '2023-01-10T12'], dtype='datetime64[h]')
        d = dict(issue=h, **self.decisions([[0., 0.]] * 2))
        issue = h.astype('datetime64[ns]').astype(np.int64)
        with self.assertRaisesRegex(ValueError, 'Undefined paired uncertainty'):
            cycle.score(np.zeros((2, 4)), np.ones((2, 4)), np.ones((2, 4)), issue, d)

    def test_g1_history_units_and_masks(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            hours = np.array(['2021-08-23T12'], dtype='datetime64[h]')
            path = folder / 'val_diagnostics.npz'
            np.savez(
                path,
                issue=hours.astype('datetime64[ns]').astype('int64'),
                oF=[[900.0, 3.0, 6.0]],
                oF_mask=[[1, 1, 1]],
                oS=[[[800.0, 2.0, 5.0]]],
                oS_mask=[[[1, 1, 1]]],
                dS=[[[0.0, 1.0]]],
                dS_mask=[[1.0]],
            )
            calibration = dict(
                stations=['farm', 1], rules=[dict(method='rma', b=2), dict(method='offset', b=1)]
            )
            catalog = dict(
                data=dict(upstream=dict(stations=[dict(src_id=1, distance_km=30, bearing_deg=0)]))
            )
            with patch.object(cycle, 'read_json', return_value=catalog):
                observed, dirs, _ = cycle.g1_observations(
                    'Kelmarsh', folder, hours, dict(artifacts={path.name: cycle.digest(path)}), calibration
                )
            np.testing.assert_array_equal(observed, [[6.0, 3.0]])
            np.testing.assert_array_equal(dirs, [[0.0]])

    def test_hot_adapter_does_not_use_issue_or_later_winds(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            h = np.datetime64('2023-11-01T12', 'h')
            axis = h + np.arange(-3, 3) * cycle.HOUR
            readings = np.array([[8.0, 7.0], [1.0, 3.0], [3.0, 2.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
            path = folder / 'nwp_hourly.npz'
            stations = dict(stations=[dict(latitude=57.0, longitude=-2.0, distance_km=25, bearing_deg=0)])
            cal = dict(
                points=[[56.0, -2.0], [57.0, -2.0]],
                rules=[dict(method='rma', b=2), dict(method='offset', b=1)],
            )
            for future in (0.0, 10000.0):
                readings[3:] = future
                np.savez(
                    path,
                    hours=axis,
                    calibrated=readings,
                    calibrated_mask=np.ones_like(readings),
                    directions=np.array([[0.0], [0.0], [40.0], [90.0], [180.0], [270.0]]),
                )
                with patch.object(cycle, 'read_json', return_value=stations):
                    obs, dirs, _ = cycle.hot_observations(
                        folder, np.array([h]), dict(artifacts={path.name: cycle.digest(path)}), cal
                    )
                np.testing.assert_array_equal(obs, [[4.0, -1.0]])
                np.testing.assert_array_equal(dirs, [[40.0]])

    def test_three_choices_freeze_before_labels_and_run_cannot_repeat(self):
        with tempfile.TemporaryDirectory() as tmp:
            logs = Path(tmp)
            out = logs / 'forecast_cycle_selection/v1'
            hours = np.array(['2021-07-14T12'], dtype='datetime64[h]')
            issue = hours.astype('datetime64[ns]').astype(np.int64)
            pack = dict(issue=issue, turbines=np.array([1]), truth=np.zeros((1, 4)))
            inputs = {}
            for farm in cycle.FARMS:
                keys = logs / (farm + '.npz')
                inputs[farm] = (
                    keys,
                    {k: cycle.key_hash(v) for k, v in pack.items()},
                    issue,
                    hours,
                    [np.ones((1, 4)), np.zeros((1, 4))],
                )

            def freeze(farm, *args):
                # Key files do not even exist until choices have been generated for all farms.
                if farm == cycle.FARMS[-1]:
                    for keys, *rest in inputs.values():
                        np.savez(keys, **pack)
                return dict(issue=hours, **self.decisions([[0.0, 0.0]]))

            original_score = cycle.score

            def checked_score(*args):
                self.assertTrue((out / 'selection_freeze.json').is_file())
                self.assertTrue(all((out / (f + '_choices.npz')).is_file() for f in cycle.FARMS))
                return original_score(*args)

            with patch.object(cycle, 'read_forecast_inputs', return_value=inputs), patch.object(
                cycle, 'decisions_for', side_effect=freeze
            ), patch.object(cycle, 'score', side_effect=checked_score):
                cycle.run(logs)
            self.assertTrue(cycle.read_json(out / 'results.json')['continue_line'])
            with self.assertRaises(FileExistsError):
                cycle.run(logs)


if __name__ == '__main__':
    unittest.main()
