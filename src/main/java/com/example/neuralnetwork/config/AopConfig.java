package com.example.neuralnetwork.config;

import com.example.neuralnetwork.aop.LoggingAspect;
import com.example.neuralnetwork.aop.SecurityAspect;
import com.example.neuralnetwork.model.NeuralNetwork;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;
import org.springframework.context.annotation.EnableAspectJAutoProxy;

/**
 * Configuration Spring minimale, <b>sans Spring Boot</b>.
 *
 * <p>{@link EnableAspectJAutoProxy} enregistre le createur de proxies
 * automatiques qui applique les aspects annotes {@code @Aspect} aux beans.
 * {@link NeuralNetwork} n'implementant aucune interface, Spring cree un proxy
 * <b>CGLIB</b> (sous-classe). La classe et ses methodes metier sont donc
 * volontairement non {@code final}.
 */
@Configuration
@EnableAspectJAutoProxy
public class AopConfig {

    @Bean
    public LoggingAspect loggingAspect() {
        return new LoggingAspect();
    }

    @Bean
    public SecurityAspect securityAspect() {
        return new SecurityAspect();
    }

    @Bean
    public NeuralNetwork neuralNetwork() {
        return NeuralNetwork.fullyConnected(2, 2, 1);
    }
}
