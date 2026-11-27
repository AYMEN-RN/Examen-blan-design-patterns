package com.example.neuralnetwork.config;

import com.example.neuralnetwork.activation.SigmoidActivation;
import com.example.neuralnetwork.layer.HiddenLayer;
import com.example.neuralnetwork.layer.InputLayer;
import com.example.neuralnetwork.layer.MonitoringDecorator;
import com.example.neuralnetwork.layer.NormalizationDecorator;
import com.example.neuralnetwork.layer.OutputLayer;
import com.example.neuralnetwork.model.NeuralNetwork;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;
import org.springframework.context.annotation.Import;

import java.util.List;

/**
 * Configuration de la demonstration executable : reseau <b>3-5-2</b>,
 * fonctions d'activation Sigmoid, couche cachee decoree par
 * {@link NormalizationDecorator} puis {@link MonitoringDecorator}.
 *
 * <p>Le bean {@link NeuralNetwork} passe par le proxy Spring : les aspects
 * {@code LoggingAspect} et {@code SecurityAspect} s'appliquent aux appels
 * {@code train}/{@code fit}/{@code predict} effectues depuis {@code Main}.
 */
@Configuration
@Import(AspectsConfig.class)
public class DemoConfig {

    /**
     * Couche cachee 5 neurones (Sigmoid), normalisee puis surveillee.
     * Exposee comme bean pour que la demonstration puisse lire le nombre
     * d'appels a {@code forward()}.
     */
    @Bean
    public MonitoringDecorator hiddenLayerMonitor() {
        HiddenLayer hidden = new HiddenLayer("hidden", 5, new SigmoidActivation());
        return new MonitoringDecorator(new NormalizationDecorator(hidden));
    }

    @Bean
    public NeuralNetwork neuralNetwork(MonitoringDecorator hiddenLayerMonitor) {
        return new NeuralNetwork(List.of(
                new InputLayer("input", 3),
                hiddenLayerMonitor,
                new OutputLayer("output", 2, new SigmoidActivation())));
    }
}
