import errno
import json
import unittest
from unittest.mock import Mock, patch
import control_panel as panel


class LauncherTests(unittest.TestCase):
    def current_capacity(self):
        return {"max_vehicles":panel.MAX_VEHICLES,"ui_version":panel.UI_VERSION}

    def new_server(self,port):
        server=Mock(server_port=port)
        server.serve_forever.side_effect=KeyboardInterrupt
        return server

    def test_fleet_launcher_reuses_running_panel_and_opens_fleet_screen(self):
        with patch.object(panel,"LocalHTTPServer",side_effect=OSError(10048,"busy")), \
             patch.object(panel,"existing_control_panel",return_value=True), \
             patch.object(panel,"existing_panel_capabilities",return_value=self.current_capacity()), \
             patch.object(panel.webbrowser,"open") as browser:
            self.assertEqual(panel.main(["--fleet"]),0)
            browser.assert_called_once_with("http://127.0.0.1:8766/fleet")

    def test_busy_own_server_reopens_without_starting_or_stopping_it(self):
        with patch.object(panel,"LocalHTTPServer",side_effect=OSError(10048,"busy")), \
             patch.object(panel,"existing_control_panel",return_value=True), \
             patch.object(panel,"existing_panel_capabilities",return_value=self.current_capacity()), \
             patch.object(panel.webbrowser,"open") as browser:
            self.assertEqual(panel.main([]),0)
            browser.assert_called_once_with("http://127.0.0.1:8766/")

    def test_no_open_is_respected(self):
        with patch.object(panel,"LocalHTTPServer",side_effect=OSError(errno.EADDRINUSE,"busy")), \
             patch.object(panel,"existing_control_panel",return_value=True), \
             patch.object(panel,"existing_panel_capabilities",return_value=self.current_capacity()), \
             patch.object(panel.webbrowser,"open") as browser:
            self.assertEqual(panel.main(["--no-open"]),0)
            browser.assert_not_called()

    def test_different_service_is_not_reused(self):
        with patch.object(panel,"LocalHTTPServer",side_effect=OSError(10048,"busy")), \
             patch.object(panel,"existing_control_panel",return_value=False), \
             patch.object(panel.webbrowser,"open") as browser:
            self.assertEqual(panel.main([]),2)
            browser.assert_not_called()

    def test_other_bind_error_does_not_probe_server(self):
        with patch.object(panel,"LocalHTTPServer",side_effect=OSError(13,"denied")), \
             patch.object(panel,"existing_control_panel") as probe:
            self.assertEqual(panel.main([]),2)
            probe.assert_not_called()

    def test_legacy_page_is_recognised_without_its_editable_title(self):
        with patch.object(panel,"local_response",side_effect=[
                (404,"{}"),(200,"X-Run-Token /api/run /calibration/report.html")]):
            self.assertTrue(panel.existing_control_panel(8766))
        with patch.object(panel,"local_response",return_value=(200,'{"service":"different"}')):
            self.assertFalse(panel.existing_control_panel(8766))

    def test_another_workspace_is_not_reused(self):
        with patch.object(panel,"local_response",return_value=(
                200,'{"service":"ev_battery_simulator","workspace":"different"}')):
            self.assertFalse(panel.existing_control_panel(8766))

    def test_health_capacity_is_trusted_only_for_same_workspace(self):
        own=dict(service=panel.APP_ID,workspace=str(panel.ROOT.resolve()),
                 max_vehicles=panel.MAX_VEHICLES,ui_version=panel.UI_VERSION)
        with patch.object(panel,"local_response",return_value=(200,json.dumps(own))) as request:
            self.assertEqual(panel.existing_panel_capabilities(8766),self.current_capacity())
            request.assert_called_once_with(8766,"/api/health")
        for changed in ({"workspace":"another"},{"service":"other"}):
            with patch.object(panel,"local_response",return_value=(200,json.dumps(dict(own,**changed)))):
                self.assertIsNone(panel.existing_panel_capabilities(8766))

    def test_old_health_probes_fleet_capacity_or_returns_unknown_for_owned_server(self):
        own=json.dumps(dict(service=panel.APP_ID,workspace=str(panel.ROOT.resolve())))
        with patch.object(panel,"local_response",side_effect=[(200,own),(200,'{"max_vehicles":5}')]) as request:
            self.assertEqual(panel.existing_panel_capabilities(8766),{"max_vehicles":5,"ui_version":None})
            self.assertEqual(request.call_args_list[-1].args,(8766,"/api/fleet"))
        with patch.object(panel,"local_response",side_effect=[(200,own),(404,"{}")]):
            self.assertEqual(panel.existing_panel_capabilities(8766),{"max_vehicles":None,"ui_version":None})
        with patch.object(panel,"local_response",return_value=(404,"{}")):
            self.assertIsNone(panel.existing_panel_capabilities(8766))

    def test_stale_five_vehicle_server_is_kept_and_new_port_starts(self):
        server=self.new_server(8767)
        with patch.object(panel,"LocalHTTPServer",side_effect=[OSError(10048,"busy"),server]) as bind, \
             patch.object(panel,"existing_control_panel",return_value=True), \
             patch.object(panel,"existing_panel_capabilities",return_value={"max_vehicles":5}), \
             patch.object(panel.webbrowser,"open") as browser:
            self.assertEqual(panel.main([]),0)
            self.assertEqual([call.args[0] for call in bind.call_args_list],[("127.0.0.1",8766),("127.0.0.1",8767)])
            browser.assert_called_once_with("http://127.0.0.1:8767/")
            server.serve_forever.assert_called_once()
            server.server_close.assert_called_once()

    def test_old_2rc_server_with_same_fleet_capacity_is_not_reused_for_dfn(self):
        server=self.new_server(8767)
        with patch.object(panel,"LocalHTTPServer",side_effect=[OSError(10048,"busy"),server]), \
             patch.object(panel,"existing_control_panel",return_value=True), \
             patch.object(panel,"existing_panel_capabilities",return_value={
                 "max_vehicles":panel.MAX_VEHICLES,"ui_version":"fleet_registry_100_v1"}), \
             patch.object(panel.webbrowser,"open") as browser:
            self.assertEqual(panel.main([]),0)
            browser.assert_called_once_with("http://127.0.0.1:8767/")
            server.serve_forever.assert_called_once()

    def test_unknown_capacity_on_verified_own_server_uses_new_port_without_browser(self):
        server=self.new_server(8767)
        with patch.object(panel,"LocalHTTPServer",side_effect=[OSError(10048,"busy"),server]), \
             patch.object(panel,"existing_control_panel",return_value=True), \
             patch.object(panel,"existing_panel_capabilities",return_value={"max_vehicles":None}), \
             patch.object(panel.webbrowser,"open") as browser:
            self.assertEqual(panel.main(["--no-open"]),0)
            browser.assert_not_called()
            server.serve_forever.assert_called_once()

    def test_foreign_occupied_fallback_port_is_skipped(self):
        server=self.new_server(8768)
        with patch.object(panel,"LocalHTTPServer",side_effect=[OSError(10048,"busy"),OSError(10048,"busy"),server]) as bind, \
             patch.object(panel,"existing_control_panel",side_effect=[True,False]), \
             patch.object(panel,"existing_panel_capabilities",return_value={"max_vehicles":5}) as capacity, \
             patch.object(panel.webbrowser,"open") as browser:
            self.assertEqual(panel.main(["--fleet"]),0)
            self.assertEqual(bind.call_count,3)
            capacity.assert_called_once_with(8766)
            browser.assert_called_once_with("http://127.0.0.1:8768/fleet")

    def test_compatible_next_server_is_reused(self):
        with patch.object(panel,"LocalHTTPServer",side_effect=OSError(10048,"busy")) as bind, \
             patch.object(panel,"existing_control_panel",return_value=True), \
             patch.object(panel,"existing_panel_capabilities",side_effect=[{"max_vehicles":5},self.current_capacity()]), \
             patch.object(panel.webbrowser,"open") as browser:
            self.assertEqual(panel.main([]),0)
            self.assertEqual(bind.call_count,2)
            browser.assert_called_once_with("http://127.0.0.1:8767/")

    def test_primary_requires_workspace_verification_even_if_legacy_page_looks_familiar(self):
        with patch.object(panel,"LocalHTTPServer",side_effect=OSError(10048,"busy")) as bind, \
             patch.object(panel,"existing_control_panel",return_value=True), \
             patch.object(panel,"existing_panel_capabilities",return_value=None), \
             patch.object(panel.webbrowser,"open") as browser:
            self.assertEqual(panel.main([]),2)
            self.assertEqual(bind.call_count,1)
            browser.assert_not_called()

    def test_fallback_is_bounded_to_four_additional_ports(self):
        with patch.object(panel,"LocalHTTPServer",side_effect=OSError(10048,"busy")) as bind, \
             patch.object(panel,"existing_control_panel",side_effect=[True,False,False,False,False]), \
             patch.object(panel,"existing_panel_capabilities",return_value={"max_vehicles":5}), \
             patch.object(panel.webbrowser,"open") as browser:
            self.assertEqual(panel.main([]),2)
            self.assertEqual([call.args[0][1] for call in bind.call_args_list],list(range(8766,8771)))
            browser.assert_not_called()


if __name__=="__main__":
    unittest.main()
