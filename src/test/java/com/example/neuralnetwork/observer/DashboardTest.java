package com.example.neuralnetwork.observer;

import com.example.neuralnetwork.layer.InputLayer;
import com.example.neuralnetwork.layer.OutputLayer;
import com.example.neuralnetwork.model.NeuralNetwork;
import com.example.neuralnetwork.state.NetworkStateType;
import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Observateur concret {@link Dashboard} : enregistrement, ordre, compte rendu,
 * historique en lecture seule.
 */
class DashboardTest {

    private static NeuralNetwork net() {
        return new NeuralNetwork(List.of(new InputLayer("i", 1), new OutputLayer("o", 1)));
    }

    private static double[][] in() {
        return new double[][]{{1.0}};
    }

    private static double[][] out() {
        return new double[][]{{1.0}};
    }

    @Test
    void recordsNetworkTransitionsInOrder() {
        NeuralNetwork net = net();
        Dashboard dashboard = new Dashboard();
        net.subscribe(dashboard);

        net.train(in(), out());

        assertEquals(2, dashboard.eventCount());
        List<NetworkEvent> history = dashboard.history();
        assertEquals(NetworkStateType.CONSTRUCTION, history.get(0).previous());
        assertEquals(NetworkStateType.TRAINING, history.get(0).current());
        assertEquals(NetworkStateType.TRAINING, history.get(1).previous());
        assertEquals(NetworkStateType.TRAINED, history.get(1).current());
        assertEquals(2, dashboard.lastEvent().orElseThrow().sequence());
    }

    @Test
    void emptyDashboardHasNoLastEvent() {
        Dashboard dashboard = new Dashboard();
        assertEquals(0, dashboard.eventCount());
        assertTrue(dashboard.lastEvent().isEmpty());
        assertTrue(dashboard.report().contains("aucun evenement"));
    }

    @Test
    void reportListsEveryTransition() {
        NeuralNetwork net = net();
        Dashboard dashboard = new Dashboard();
        net.subscribe(dashboard);
        net.train(in(), out());

        String report = dashboard.report();
        assertTrue(report.contains("#1 : CONSTRUCTION -> TRAINING"), report);
        assertTrue(report.contains("#2 : TRAINING -> TRAINED"), report);
    }

    @Test
    void historyIsReadOnlyAndClearResetsIt() {
        NeuralNetwork net = net();
        Dashboard dashboard = new Dashboard();
        net.subscribe(dashboard);
        net.train(in(), out());

        assertThrows(UnsupportedOperationException.class,
                () -> dashboard.history().clear());

        dashboard.clear();
        assertEquals(0, dashboard.eventCount());
        assertTrue(dashboard.lastEvent().isEmpty());
        assertTrue(dashboard.history().isEmpty());
    }

    @Test
    void dashboardReceivesNothingWhenNotSubscribed() {
        NeuralNetwork net = net();
        Dashboard dashboard = new Dashboard();

        net.train(in(), out());

        assertEquals(0, dashboard.eventCount());
    }
}
