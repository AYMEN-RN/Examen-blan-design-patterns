package com.example.neuralnetwork.config;

import com.example.neuralnetwork.model.NeuralNetwork;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;
import org.springframework.context.annotation.Import;

/**
 * Configuration Spring utilisee par les tests AOP : infrastructure partagee
 * ({@link AspectsConfig}) + un petit reseau 2-2-1.
 *
 * <p>Le bean {@link NeuralNetwork} n'implementant aucune interface, Spring cree
 * un proxy <b>CGLIB</b> (sous-classe). La classe et ses methodes metier sont
 * donc volontairement non {@code final}.
 */
@Configuration
@Import(AspectsConfig.class)
public class AopConfig {

    @Bean
    public NeuralNetwork neuralNetwork() {
        return NeuralNetwork.fullyConnected(2, 2, 1);
    }
}
